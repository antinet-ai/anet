#ifndef ANET_RUNTIME_MICRO_KERNELS_INTERNAL_REFERENCE_QUANTIZE_H_
#define ANET_RUNTIME_MICRO_KERNELS_INTERNAL_REFERENCE_QUANTIZE_H_

#include <algorithm>
#include <limits>
#include <vector>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/cppmath.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/types.h"

namespace anet_runtime {
namespace micro {

namespace reference_ops {

template <typename InputT, typename OutputT>
inline void AffineQuantize(const anet_runtime::micro::QuantizationParams& op_params,
                           const RuntimeShape& input_shape,
                           const InputT* input_data,
                           const RuntimeShape& output_shape,
                           OutputT* output_data) {
  const int32_t zero_point = op_params.zero_point;
  const double scale = op_params.scale;
  const int flat_size = MatchingFlatSize(input_shape, output_shape);
  static constexpr int32_t min_val = std::numeric_limits<OutputT>::min();
  static constexpr int32_t max_val = std::numeric_limits<OutputT>::max();

  for (int i = 0; i < flat_size; i++) {
    const InputT val = input_data[i];
    const int64_t unclamped =
        static_cast<int64_t>(SafeCast<int32_t>(
            AnetRuntimeRound(val / static_cast<float>(scale)))) +
        zero_point;
    const int64_t clamped =
        std::min<int64_t>(std::max<int64_t>(unclamped, min_val), max_val);
    output_data[i] = static_cast<OutputT>(clamped);
  }
}

// Quantizes per-channel.
template <typename InputT, typename OutputT>
inline void PerChannelQuantize(
    const anet_runtime::micro::PerChannelQuantizationParams& op_params,
    const RuntimeShape& input_shape, const InputT* input_data,
    const RuntimeShape& output_shape, OutputT* output_data) {
  // Ensure flat size is same.
  MatchingFlatSize(input_shape, output_shape);

  const int32_t* zero_point = op_params.zero_point;
  const float* scale = op_params.scale;
  const int32_t quantized_dimension = op_params.quantized_dimension;
  const int32_t num_dims = input_shape.DimensionsCount();
  const int32_t* dims_data = input_shape.DimsData();
  std::vector<int> current_dim(num_dims, 0);
  static constexpr int32_t min_val = std::numeric_limits<OutputT>::min();
  static constexpr int32_t max_val = std::numeric_limits<OutputT>::max();

  do {
    size_t offset =
        ReducedOutputOffset(num_dims, reinterpret_cast<const int*>(dims_data),
                            current_dim.data(), 0, nullptr);
    const InputT val = input_data[offset];
    const int channel = current_dim[quantized_dimension];
    int32_t unclamped = static_cast<int32_t>(AnetRuntimeRound(
                            val / static_cast<float>(scale[channel]))) +
                        zero_point[channel];
    int32_t clamped = std::min(std::max(unclamped, min_val), max_val);
    output_data[offset] = static_cast<OutputT>(clamped);
  } while (NextIndex(num_dims, reinterpret_cast<const int*>(dims_data),
                     current_dim.data()));
}

}  // namespace reference_ops

}  // namespace micro
}  // namespace anet_runtime
#endif  // ANET_RUNTIME_MICRO_KERNELS_INTERNAL_REFERENCE_QUANTIZE_H_
