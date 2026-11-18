#ifndef ANET_RUNTIME_MICRO_KERNELS_ACTIVATIONS_H_
#define ANET_RUNTIME_MICRO_KERNELS_ACTIVATIONS_H_

#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
extern const int kActivationsInputTensor;
extern const int kActivationsOutputTensor;

struct ReluOpData {
  ReluParams params;
};

struct Relu6OpData {
  int32_t six;
  int32_t zero;
};

template <typename T>
void ReluQuantized(const ReluOpData& data, const RuntimeShape& input_shape,
                   const RuntimeShape& output_shape, const T* input_data,
                   T* output_data) {
  const int flat_size = MatchingFlatSize(input_shape, output_shape);
  for (int i = 0; i < flat_size; ++i) {
    const int32_t val = static_cast<int32_t>(input_data[i]);
    int32_t clamped =
        data.params.output_offset +
        MultiplyByQuantizedMultiplier(val - data.params.input_offset,
                                      data.params.output_multiplier,
                                      data.params.output_shift);
    clamped = std::max(data.params.quantized_activation_min, clamped);
    clamped = std::min(data.params.quantized_activation_max, clamped);
    output_data[i] = static_cast<T>(clamped);
  }
}

template <typename T>
AnetRuntimeStatus CalculateReluOpData(const AnetRuntimeTensor* input,
                                      AnetRuntimeTensor* output,
                                      ReluOpData* data);

void ReluFloat(const RuntimeShape& input_shape, const float* input_data,
               const RuntimeShape& output_shape, float* output_data);

void Relu6Float(const RuntimeShape& input_shape, const float* input_data,
                const RuntimeShape& output_shape, float* output_data);

template <typename T>
void Relu6Quantized(T lower, T upper, const RuntimeShape& input_shape,
                    const T* input_data, const RuntimeShape& output_shape,
                    T* output_data) {
  const int flat_size = MatchingFlatSize(input_shape, output_shape);
  for (int i = 0; i < flat_size; ++i) {
    const T val = input_data[i];
    const T clamped = val > upper ? upper : val < lower ? lower : val;
    output_data[i] = clamped;
  }
}

AnetRuntimeStatus ReluPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node);

AnetRuntimeStatus Relu6Prepare(AnetRuntimeContext* context, AnetRuntimeNode* node);

}  // namespace micro

using micro::Relu6OpData;
using micro::ReluOpData;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_ACTIVATIONS_H_
