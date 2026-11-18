#include "anet_runtime/micro/kernels/internal/reference/add.h"

#include <algorithm>
#include <limits>

#include "mli_api.h"  // NOLINT
#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/arc_mli/mli_slicers.h"
#include "anet_runtime/micro/kernels/arc_mli/mli_tf_utils.h"
#include "anet_runtime/micro/kernels/arc_mli/scratch_buf_mgr.h"
#include "anet_runtime/micro/kernels/arc_mli/scratch_buffers.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/add.h"
#include "anet_runtime/micro/kernels/internal/reference/process_broadcast_shapes.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
constexpr int kInputTensor1 = 0;
constexpr int kInputTensor2 = 1;
constexpr int kOutputTensor = 0;

struct OpData {
  bool requires_broadcast;

  // These fields are used in both the general 8-bit -> 8bit quantized path,
  // and the special 16-bit -> 16bit quantized path
  int input1_shift;
  int input2_shift;
  int32_t output_activation_min;
  int32_t output_activation_max;

  // These fields are used only in the general 8-bit -> 8bit quantized path
  int32_t input1_multiplier;
  int32_t input2_multiplier;
  int32_t output_multiplier;
  int output_shift;
  int left_shift;
  int32_t input1_offset;
  int32_t input2_offset;
  int32_t output_offset;

  // Used only for float evals:
  float output_activation_min_f32;
  float output_activation_max_f32;

  // The result of checking if MLI optimized version of tensors can be used.
  bool is_mli_applicable;

  // Tensors in MLI format.
  mutable ops::micro::MliTensorInterface mli_input1;
  mutable ops::micro::MliTensorInterface mli_input2;
  mutable ops::micro::MliTensorInterface mli_out;
};

AnetRuntimeStatus CalculateOpData(AnetRuntimeContext* context, AnetRuntimeAddParams* params,
                             const AnetRuntimeTensor* input1,
                             const AnetRuntimeTensor* input2, AnetRuntimeTensor* output,
                             OpData* data) {
  data->requires_broadcast = !HaveSameShapes(input1, input2);

  if (output->type == kAnetRuntimeUInt8 || output->type == kAnetRuntimeInt8) {
    ANET_RUNTIME_ENSURE_STATUS(CalculateActivationRangeQuantized(
        context, params->activation, output, &data->output_activation_min,
        &data->output_activation_max));

    // MLI 2.0 optimized version only supports int8_t datatype and min/max
    // within container range. Broadcasting isn't supported on the primitive
    // level (but might be implemented as part of slicing in future)
#ifdef MLI_2_0  //
    data->is_mli_applicable =
        (input1->type == kAnetRuntimeInt8) && (input2->type == kAnetRuntimeInt8) &&
        (output->type == kAnetRuntimeInt8) && !data->requires_broadcast &&
        data->output_activation_min == std::numeric_limits<int8_t>::min() &&
        data->output_activation_max == std::numeric_limits<int8_t>::max();
#else
    data->is_mli_applicable = false;
#endif

    if (data->is_mli_applicable) {
      data->mli_input1 =
          ops::micro::MliTensorInterface(static_cast<mli_tensor*>(
              context->AllocatePersistentBuffer(context, sizeof(mli_tensor))));
      data->mli_input2 =
          ops::micro::MliTensorInterface(static_cast<mli_tensor*>(
              context->AllocatePersistentBuffer(context, sizeof(mli_tensor))));
      data->mli_out = ops::micro::MliTensorInterface(static_cast<mli_tensor*>(
          context->AllocatePersistentBuffer(context, sizeof(mli_tensor))));

      ops::micro::ConvertToMliTensor(input1, &data->mli_input1);
      ops::micro::ConvertToMliTensor(input2, &data->mli_input2);
      ops::micro::ConvertToMliTensor(output, &data->mli_out);
      /* Flatten tensors to simplify the process (as we don't support
       * broadcasting). */
      data->mli_input1.Shape()[0] =
          mli_hlp_count_elem_num(data->mli_input1.MliTensor(), 0);
      data->mli_input2.Shape()[0] =
          mli_hlp_count_elem_num(data->mli_input2.MliTensor(), 0);
      data->mli_out.Shape()[0] =
          mli_hlp_count_elem_num(data->mli_out.MliTensor(), 0);
      data->mli_input1.MemStride()[0] = data->mli_input2.MemStride()[0] = 1;
      data->mli_out.MemStride()[0] = 1;
      *data->mli_input1.Rank() = *data->mli_input2.Rank() = 1;
      *data->mli_out.Rank() = 1;
    }
  } else {
    data->is_mli_applicable = false;
  }

#if !defined(ANET_RUNTIME_STRIP_REFERENCE_IMPL)
  if (output->type == kAnetRuntimeInt8 || output->type == kAnetRuntimeInt16) {
    // 8bit -> 8bit general quantized path, with general rescalings
    data->input1_offset = -input1->params.zero_point;
    data->input2_offset = -input2->params.zero_point;
    data->output_offset = output->params.zero_point;
    data->left_shift = (output->type == kAnetRuntimeInt16) ? 15 : 20;
    const double twice_max_input_scale =
        2 * static_cast<double>(
                std::max(input1->params.scale, input2->params.scale));
    const double real_input1_multiplier =
        static_cast<double>(input1->params.scale) / twice_max_input_scale;
    const double real_input2_multiplier =
        static_cast<double>(input2->params.scale) / twice_max_input_scale;
    const double real_output_multiplier =
        twice_max_input_scale /
        ((1 << data->left_shift) * static_cast<double>(output->params.scale));

    ANET_RUNTIME_ENSURE_STATUS(QuantizeMultiplierSmallerThanOneExp(
        real_input1_multiplier, &data->input1_multiplier, &data->input1_shift));

    ANET_RUNTIME_ENSURE_STATUS(QuantizeMultiplierSmallerThanOneExp(
        real_input2_multiplier, &data->input2_multiplier, &data->input2_shift));

    ANET_RUNTIME_ENSURE_STATUS(QuantizeMultiplierSmallerThanOneExp(
        real_output_multiplier, &data->output_multiplier, &data->output_shift));

    ANET_RUNTIME_ENSURE_STATUS(CalculateActivationRangeQuantized(
        context, params->activation, output, &data->output_activation_min,
        &data->output_activation_max));
  } else if (output->type == kAnetRuntimeFloat32) {
    CalculateActivationRange(params->activation,
                             &data->output_activation_min_f32,
                             &data->output_activation_max_f32);
#endif  // !defined(ANET_RUNTIME_STRIP_REFERENCE_IMPL)
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalAdd(AnetRuntimeContext* context, AnetRuntimeNode* node,
                     AnetRuntimeAddParams* params, const OpData* data,
                     const AnetRuntimeEvalTensor* input1,
                     const AnetRuntimeEvalTensor* input2, AnetRuntimeEvalTensor* output) {
#if !defined(ANET_RUNTIME_STRIP_REFERENCE_IMPL)
  anet_runtime::micro::ArithmeticParams op_params;
  SetActivationParams(data->output_activation_min_f32,
                      data->output_activation_max_f32, &op_params);
  if (data->requires_broadcast) {
    reference_ops::BroadcastAdd4DSlow(
        op_params, anet_runtime::micro::GetTensorShape(input1),
        anet_runtime::micro::GetTensorData<float>(input1),
        anet_runtime::micro::GetTensorShape(input2),
        anet_runtime::micro::GetTensorData<float>(input2),
        anet_runtime::micro::GetTensorShape(output),
        anet_runtime::micro::GetTensorData<float>(output));
  } else {
    reference_ops::Add(op_params, anet_runtime::micro::GetTensorShape(input1),
                       anet_runtime::micro::GetTensorData<float>(input1),
                       anet_runtime::micro::GetTensorShape(input2),
                       anet_runtime::micro::GetTensorData<float>(input2),
                       anet_runtime::micro::GetTensorShape(output),
                       anet_runtime::micro::GetTensorData<float>(output));
  }
  return kAnetRuntimeOk;
#else
  MicroPrintf("Node configuration is not supported by ARC MLI Library.");
  return kAnetRuntimeError;
#endif
}

AnetRuntimeStatus EvalAddQuantized(AnetRuntimeContext* context, AnetRuntimeNode* node,
                              AnetRuntimeAddParams* params, const OpData* data,
                              const AnetRuntimeEvalTensor* input1,
                              const AnetRuntimeEvalTensor* input2,
                              AnetRuntimeEvalTensor* output) {
#if !defined(ANET_RUNTIME_STRIP_REFERENCE_IMPL)
  anet_runtime::micro::ArithmeticParams op_params;
  op_params.left_shift = data->left_shift;
  op_params.input1_offset = data->input1_offset;
  op_params.input1_multiplier = data->input1_multiplier;
  op_params.input1_shift = data->input1_shift;
  op_params.input2_offset = data->input2_offset;
  op_params.input2_multiplier = data->input2_multiplier;
  op_params.input2_shift = data->input2_shift;
  op_params.output_offset = data->output_offset;
  op_params.output_multiplier = data->output_multiplier;
  op_params.output_shift = data->output_shift;
  SetActivationParams(data->output_activation_min, data->output_activation_max,
                      &op_params);
  bool need_broadcast = reference_ops::ProcessBroadcastShapes(
      anet_runtime::micro::GetTensorShape(input1),
      anet_runtime::micro::GetTensorShape(input2), &op_params);

  switch (output->type) {
    case kAnetRuntimeInt8: {
      if (need_broadcast) {
        reference_integer_ops::BroadcastAdd4DSlow(
            op_params, anet_runtime::micro::GetTensorShape(input1),
            anet_runtime::micro::GetTensorData<int8_t>(input1),
            anet_runtime::micro::GetTensorShape(input2),
            anet_runtime::micro::GetTensorData<int8_t>(input2),
            anet_runtime::micro::GetTensorShape(output),
            anet_runtime::micro::GetTensorData<int8_t>(output));
      } else {
        reference_integer_ops::Add(
            op_params, anet_runtime::micro::GetTensorShape(input1),
            anet_runtime::micro::GetTensorData<int8_t>(input1),
            anet_runtime::micro::GetTensorShape(input2),
            anet_runtime::micro::GetTensorData<int8_t>(input2),
            anet_runtime::micro::GetTensorShape(output),
            anet_runtime::micro::GetTensorData<int8_t>(output));
      }
      break;
    }
    case kAnetRuntimeInt16: {
      if (need_broadcast) {
        reference_ops::BroadcastAdd4DSlow(
            op_params, anet_runtime::micro::GetTensorShape(input1),
            anet_runtime::micro::GetTensorData<int16_t>(input1),
            anet_runtime::micro::GetTensorShape(input2),
            anet_runtime::micro::GetTensorData<int16_t>(input2),
            anet_runtime::micro::GetTensorShape(output),
            anet_runtime::micro::GetTensorData<int16_t>(output));
      } else {
        reference_ops::Add(op_params, anet_runtime::micro::GetTensorShape(input1),
                           anet_runtime::micro::GetTensorData<int16_t>(input1),
                           anet_runtime::micro::GetTensorShape(input2),
                           anet_runtime::micro::GetTensorData<int16_t>(input2),
                           anet_runtime::micro::GetTensorShape(output),
                           anet_runtime::micro::GetTensorData<int16_t>(output),
                           false);
      }
      break;
    }
    default:
      MicroPrintf("Type %s (%d) not supported.",
                  AnetRuntimeTypeGetName(output->type), output->type);
      return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
#else
  MicroPrintf("Node configuration is not supported by ARC MLI Library.");
  return kAnetRuntimeError;
#endif
}

AnetRuntimeStatus EvalMLIAddInt8(AnetRuntimeContext* context, AnetRuntimeNode* node,
                            AnetRuntimeAddParams* params, const OpData* data,
                            const AnetRuntimeEvalTensor* input1,
                            const AnetRuntimeEvalTensor* input2,
                            AnetRuntimeEvalTensor* output) {
#ifdef MLI_2_0
  ANET_RUNTIME_ENSURE(context, data->is_mli_applicable == true);
  ANET_RUNTIME_ENSURE(context, input1->type == kAnetRuntimeInt8);
  ANET_RUNTIME_ENSURE(context, input2->type == kAnetRuntimeInt8);
  ANET_RUNTIME_ENSURE(context, output->type == kAnetRuntimeInt8);

  ops::micro::MliTensorAttachBuffer<int8_t>(input1, &data->mli_input1);
  ops::micro::MliTensorAttachBuffer<int8_t>(input2, &data->mli_input2);
  ops::micro::MliTensorAttachBuffer<int8_t>(output, &data->mli_out);

  // mli_mov config and tensors for data in fast (local) memory with interface
  mli_mov_cfg_t copy_config;
  mli_mov_cfg_for_copy(&copy_config);
  mli_tensor input1_local_tsr = *data->mli_input1.MliTensor();
  mli_tensor input2_local_tsr = *data->mli_input2.MliTensor();
  mli_tensor out_local_tsr = *data->mli_out.MliTensor();
  ops::micro::MliTensorInterface input1_local(&input1_local_tsr);
  ops::micro::MliTensorInterface input2_local(&input2_local_tsr);
  ops::micro::MliTensorInterface out_local(&out_local_tsr);

  /* allocate the local buffers, and compute the slice size */
  ANET_RUNTIME_ENSURE_STATUS(ops::micro::get_arc_scratch_buffer_for_eltwise_tensors(
      context, &input1_local, &input2_local, &out_local));
  ANET_RUNTIME_ENSURE(context, *input1_local.Rank() == 1 &&
                              *input2_local.Rank() == 1 &&
                              *out_local.Rank() == 1);
  uint32_t min_capacity = *input1_local.DataCapacity();
  min_capacity = std::min(min_capacity, *input2_local.DataCapacity());
  min_capacity = std::min(min_capacity, *out_local.DataCapacity());
  const int slice_dim = 0;
  const int slice_size =
      min_capacity / mli_hlp_tensor_element_size(out_local.MliTensor());

  /* is_local indicates that the tensor is already in local memory,
     so in that case the original tensor can be used,
     and there is no need to copy it to the local tensor*/
  const bool input1_is_local =
      input1_local.Data<int8_t>() == data->mli_input1.Data<int8_t>();
  const bool input2_is_local =
      input2_local.Data<int8_t>() == data->mli_input2.Data<int8_t>();
  const bool out_is_local =
      out_local.Data<int8_t>() == data->mli_out.Data<int8_t>();

  ops::micro::TensorSlicer input1_slice(data->mli_input1.MliTensor(), slice_dim,
                                        slice_size);
  ops::micro::TensorSlicer input2_slice(data->mli_input2.MliTensor(), slice_dim,
                                        slice_size);
  ops::micro::TensorSlicer out_slice(data->mli_out.MliTensor(), slice_dim,
                                     slice_size);

  mli_tensor* input1_tsr =
      input1_is_local ? input1_slice.Sub() : input1_local.MliTensor();
  mli_tensor* input2_tsr =
      input2_is_local ? input2_slice.Sub() : input2_local.MliTensor();
  mli_tensor* out_tsr = out_is_local ? out_slice.Sub() : out_local.MliTensor();

  while (!out_slice.Done()) {
    mli_mov_tensor_sync(input1_slice.Sub(), &copy_config, input1_tsr);
    mli_mov_tensor_sync(input2_slice.Sub(), &copy_config, input2_tsr);

    mli_krn_eltwise_add_sa8(input1_tsr, input2_tsr, out_tsr);

    mli_mov_tensor_sync(out_tsr, &copy_config, out_slice.Sub());
    input1_slice.Next();
    input2_slice.Next();
    out_slice.Next();
  }
  return kAnetRuntimeOk;
#else
  return kAnetRuntimeError;
#endif
}

void* AddInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpData));
}

AnetRuntimeStatus AddPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input1 =
      micro_context->AllocateTempInputTensor(node, kInputTensor1);
  ANET_RUNTIME_ENSURE(context, input1 != nullptr);
  AnetRuntimeTensor* input2 =
      micro_context->AllocateTempInputTensor(node, kInputTensor2);
  ANET_RUNTIME_ENSURE(context, input2 != nullptr);
  AnetRuntimeTensor* output = AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  OpData* data = static_cast<OpData*>(node->user_data);
  auto* params = reinterpret_cast<AnetRuntimeAddParams*>(node->builtin_data);

  ANET_RUNTIME_ENSURE_STATUS(
      CalculateOpData(context, params, input1, input2, output, data));

  micro_context->DeallocateTempAnetRuntimeTensor(input1);
  micro_context->DeallocateTempAnetRuntimeTensor(input2);
  micro_context->DeallocateTempAnetRuntimeTensor(output);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus AddEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  AnetRuntimeStatus ret_val = kAnetRuntimeOk;
  auto* params = reinterpret_cast<AnetRuntimeAddParams*>(node->builtin_data);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpData* data = static_cast<const OpData*>(node->user_data);

  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor1);
  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor2);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);
  if (data->is_mli_applicable) {
    ret_val =
        EvalMLIAddInt8(context, node, params, data, input1, input2, output);
  } else if (output->type == kAnetRuntimeFloat32) {
    ret_val = EvalAdd(context, node, params, data, input1, input2, output);
  } else if (output->type == kAnetRuntimeInt8 || output->type == kAnetRuntimeInt16) {
    ret_val =
        EvalAddQuantized(context, node, params, data, input1, input2, output);
  } else {
    MicroPrintf("Type %s (%d) not supported.", AnetRuntimeTypeGetName(output->type),
                output->type);
    ret_val = kAnetRuntimeError;
  }

  return ret_val;
}

ANET_MICRO_RUNTIMERegistration Register_ADD() {
  return anet_runtime::micro::RegisterOp(AddInit, AddPrepare, AddEval);
}

}  // namespace micro
}  // namespace anet_runtime
