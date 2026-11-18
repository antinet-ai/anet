#include "anet_runtime/micro/kernels/internal/reference/strided_slice.h"

#include <cmath>
#include <cstring>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/strided_slice.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
void StridedSlice_int16_hifi4opt(
    const anet_runtime::micro::StridedSliceParams& op_params,
    const RuntimeShape& unextended_input_shape, const int16_t* input_data,
    const RuntimeShape& unextended_output_shape, int16_t* output_data) {
  using ::anet_runtime::micro::strided_slice::StartForAxis;
  using ::anet_runtime::micro::strided_slice::StopForAxis;

  // Note that the output_shape is not used herein.
  anet_runtime::micro::StridedSliceParams params_copy = op_params;

  ANET_RUNTIME_DCHECK_LE(unextended_input_shape.DimensionsCount(), 5);
  ANET_RUNTIME_DCHECK_LE(unextended_output_shape.DimensionsCount(), 5);
  const RuntimeShape input_shape =
      RuntimeShape::ExtendedShape(5, unextended_input_shape);
  const RuntimeShape output_shape =
      RuntimeShape::ExtendedShape(5, unextended_output_shape);

  // Reverse and pad to 5 dimensions because that is what the runtime code
  // requires (ie. all shapes must be 5D and are given backwards).
  ::anet_runtime::micro::strided_slice::StridedSlicePadIndices(&params_copy, 5);

  const int start_0 = StartForAxis(params_copy, input_shape, 0);
  const int stop_0 = StopForAxis(params_copy, input_shape, 0, start_0);
  const int start_1 = StartForAxis(params_copy, input_shape, 1);
  const int stop_1 = StopForAxis(params_copy, input_shape, 1, start_1);
  const int start_2 = StartForAxis(params_copy, input_shape, 2);
  const int stop_2 = StopForAxis(params_copy, input_shape, 2, start_2);
  const int start_3 = StartForAxis(params_copy, input_shape, 3);
  const int stop_3 = StopForAxis(params_copy, input_shape, 3, start_3);
  const int start_4 = StartForAxis(params_copy, input_shape, 4);
  const int stop_4 = StopForAxis(params_copy, input_shape, 4, start_4);

  xa_nn_strided_slice_int16(output_data, input_data, static_cast<int>(start_0),
                            static_cast<int>(stop_0), static_cast<int>(start_1),
                            static_cast<int>(stop_1), static_cast<int>(start_2),
                            static_cast<int>(stop_2), static_cast<int>(start_3),
                            static_cast<int>(stop_3), static_cast<int>(start_4),
                            static_cast<int>(stop_4), params_copy.strides[0],
                            params_copy.strides[1], params_copy.strides[2],
                            params_copy.strides[3], params_copy.strides[4],
                            input_shape.Dims(1), input_shape.Dims(2),
                            input_shape.Dims(3), input_shape.Dims(4));
}
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5)

AnetRuntimeStatus Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const StridedSliceParams& op_params =
      *(static_cast<const StridedSliceParams*>(node->user_data));

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kStridedSliceInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kStridedSliceOutputTensor);
  switch (output->type) {
    case kAnetRuntimeFloat32:
      reference_ops::StridedSlice(op_params,
                                  anet_runtime::micro::GetTensorShape(input),
                                  anet_runtime::micro::GetTensorData<float>(input),
                                  anet_runtime::micro::GetTensorShape(output),
                                  anet_runtime::micro::GetTensorData<float>(output));
      break;
    case kAnetRuntimeInt8:
      reference_ops::StridedSlice(op_params,
                                  anet_runtime::micro::GetTensorShape(input),
                                  anet_runtime::micro::GetTensorData<int8_t>(input),
                                  anet_runtime::micro::GetTensorShape(output),
                                  anet_runtime::micro::GetTensorData<int8_t>(output));
      break;
    case kAnetRuntimeInt16:
#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
      StridedSlice_int16_hifi4opt(
          op_params, anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<int16_t>(input),
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<int16_t>(output));
#else
      reference_ops::StridedSlice(
          op_params, anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<int16_t>(input),
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<int16_t>(output));
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
      break;
    case kAnetRuntimeInt32:
      reference_ops::StridedSlice(
          op_params, anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<int32_t>(input),
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<int32_t>(output));
      break;
    case kAnetRuntimeBool:
      reference_ops::StridedSlice(op_params,
                                  anet_runtime::micro::GetTensorShape(input),
                                  anet_runtime::micro::GetTensorData<bool>(input),
                                  anet_runtime::micro::GetTensorShape(output),
                                  anet_runtime::micro::GetTensorData<bool>(output));
      break;
    default:
      MicroPrintf("Type %s (%d) not supported.", AnetRuntimeTypeGetName(input->type),
                  input->type);
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}
}  // namespace

ANET_MICRO_RUNTIMERegistration Register_STRIDED_SLICE() {
  return anet_runtime::micro::RegisterOp(StridedSliceInit, StridedSlicePrepare, Eval);
}

}  // namespace micro
}  // namespace anet_runtime
