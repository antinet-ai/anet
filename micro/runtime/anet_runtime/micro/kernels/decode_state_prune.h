#ifndef ANET_RUNTIME_MICRO_KERNELS_DECODE_STATE_PRUNE_H_
#define ANET_RUNTIME_MICRO_KERNELS_DECODE_STATE_PRUNE_H_

#include <cstdint>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/decode_state.h"

namespace anet_runtime {
namespace micro {

class DecodeStatePrune : public DecodeState {
 public:
  DecodeStatePrune() = delete;

  DecodeStatePrune(const AnetRuntimeContext* context,
                   MicroProfilerInterface* profiler)
      : DecodeState(context, profiler) {}

  virtual AnetRuntimeStatus Setup(const AnetRuntimeTensor& input,
                             const AnetRuntimeTensor& ancillary,
                             const AnetRuntimeTensor& output) override;
  virtual AnetRuntimeStatus Decode(const AnetRuntimeEvalTensor& input,
                              const AnetRuntimeEvalTensor& ancillary,
                              const AnetRuntimeEvalTensor& output) override;

 private:
  // Prune Decode Common Metadata constants
  static constexpr size_t kDcmVersionOffset = 4;

 protected:
  virtual ~DecodeStatePrune() = default;

  template <typename T>
  void DecompressToBuffer(void* buffer);

  void DecompressToBufferPerChannelInt8(void* buffer);

 protected:
  const uint8_t* compressed_indices_ = nullptr;
  size_t count_indices_ = 0;
  size_t num_channels_ = 1;
  size_t elements_per_channel_ = 0;    // computed from use_alternate_axis_
  const void* value_table_ = nullptr;  // original non-pruned values
  int8_t* zero_points_ = nullptr;      // quantized per-channel zero points
  int8_t single_zero_point_ = 0;       // single channel zero point
  bool use_alternate_axis_ = false;    // shape channel axis:
                                       // false = first, true = last

 private:
  ANET_RUNTIME_REMOVE_VIRTUAL_DELETE
};

}  // namespace micro

using micro::DecodeStatePrune;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_DECODE_STATE_PRUNE_H_
