#ifndef ANET_RUNTIME_MICRO_KERNELS_POOLING_H_
#define ANET_RUNTIME_MICRO_KERNELS_POOLING_H_

#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/pooling.h"
#include "anet_runtime/micro/kernels/internal/reference/pooling.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/micro_ops.h"
#include "anet_runtime/micro/kernels/padding.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
extern const int kPoolingInputTensor;
extern const int kPoolingOutputTensor;

struct OpDataPooling {
  AnetRuntimePaddingValues padding;
  int32_t activation_min;
  int32_t activation_max;
  float activation_min_f32;
  float activation_max_f32;
};

AnetRuntimeStatus CalculateOpDataPooling(AnetRuntimeContext* context,
                                         const AnetRuntimePoolParams* params,
                                         const AnetRuntimeTensor* input,
                                         const AnetRuntimeTensor* output,
                                         OpDataPooling* data);

AnetRuntimeStatus PoolingPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node);

void AveragePoolingEvalFloat(const AnetRuntimeContext* context,
                             const AnetRuntimeNode* node,
                             const AnetRuntimePoolParams* params,
                             const OpDataPooling* data,
                             const AnetRuntimeEvalTensor* input,
                             AnetRuntimeEvalTensor* output);

template <typename T>
void AveragePoolingEvalQuantized(AnetRuntimeContext* context, const AnetRuntimeNode* node,
                                 const AnetRuntimePoolParams* params,
                                 const OpDataPooling* data,
                                 const AnetRuntimeEvalTensor* input,
                                 AnetRuntimeEvalTensor* output) {
  ANET_RUNTIME_DCHECK(input->type == kAnetRuntimeInt8 || input->type == kAnetRuntimeInt16);

  PoolParams op_params;
  op_params.stride_height = params->stride_height;
  op_params.stride_width = params->stride_width;
  op_params.filter_height = params->filter_height;
  op_params.filter_width = params->filter_width;
  op_params.padding_values.height = data->padding.height;
  op_params.padding_values.width = data->padding.width;
  op_params.quantized_activation_min = data->activation_min;
  op_params.quantized_activation_max = data->activation_max;

  reference_integer_ops::AveragePool(op_params,
                                     anet_runtime::micro::GetTensorShape(input),
                                     anet_runtime::micro::GetTensorData<T>(input),
                                     anet_runtime::micro::GetTensorShape(output),
                                     anet_runtime::micro::GetTensorData<T>(output));
}

void MaxPoolingEvalFloat(AnetRuntimeContext* context, AnetRuntimeNode* node,
                         AnetRuntimePoolParams* params, const OpDataPooling* data,
                         const AnetRuntimeEvalTensor* input,
                         AnetRuntimeEvalTensor* output);

template <typename T>
void MaxPoolingEvalQuantized(AnetRuntimeContext* context, AnetRuntimeNode* node,
                             AnetRuntimePoolParams* params,
                             const OpDataPooling* data,
                             const AnetRuntimeEvalTensor* input,
                             AnetRuntimeEvalTensor* output) {
  ANET_RUNTIME_DCHECK(input->type == kAnetRuntimeInt8 || input->type == kAnetRuntimeInt16);

  anet_runtime::micro::PoolParams op_params;
  op_params.stride_height = params->stride_height;
  op_params.stride_width = params->stride_width;
  op_params.filter_height = params->filter_height;
  op_params.filter_width = params->filter_width;
  op_params.padding_values.height = data->padding.height;
  op_params.padding_values.width = data->padding.width;
  op_params.quantized_activation_min = data->activation_min;
  op_params.quantized_activation_max = data->activation_max;

  reference_integer_ops::MaxPool(op_params,
                                 anet_runtime::micro::GetTensorShape(input),
                                 anet_runtime::micro::GetTensorData<T>(input),
                                 anet_runtime::micro::GetTensorShape(output),
                                 anet_runtime::micro::GetTensorData<T>(output));
}

#if defined(CMSIS_NN) || defined(XTENSA)
ANET_MICRO_RUNTIMERegistration Register_AVERAGE_POOL_2D_INT8();

ANET_MICRO_RUNTIMERegistration Register_MAX_POOL_2D_INT8();

ANET_MICRO_RUNTIMERegistration Register_AVERAGE_POOL_2D_INT16();

ANET_MICRO_RUNTIMERegistration Register_MAX_POOL_2D_INT16();
#else
inline ANET_MICRO_RUNTIMERegistration Register_AVERAGE_POOL_2D_INT8() {
  return anet_runtime::Register_AVERAGE_POOL_2D();
}

inline ANET_MICRO_RUNTIMERegistration Register_MAX_POOL_2D_INT8() {
  return anet_runtime::Register_MAX_POOL_2D();
}

inline ANET_MICRO_RUNTIMERegistration Register_AVERAGE_POOL_2D_INT16() {
  return anet_runtime::Register_AVERAGE_POOL_2D();
}

inline ANET_MICRO_RUNTIMERegistration Register_MAX_POOL_2D_INT16() {
  return anet_runtime::Register_MAX_POOL_2D();
}
#endif

}  // namespace micro
using micro::OpDataPooling;
using micro::Register_AVERAGE_POOL_2D_INT16;
using micro::Register_AVERAGE_POOL_2D_INT8;
using micro::Register_MAX_POOL_2D_INT16;
using micro::Register_MAX_POOL_2D_INT8;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_POOLING_H_
