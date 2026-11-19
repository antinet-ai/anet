#ifndef ANET_RUNTIME_MICRO_KERNELS_DECODE_STATE_LUT_H_
#define ANET_RUNTIME_MICRO_KERNELS_DECODE_STATE_LUT_H_

#include <cstdint>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/decode_state.h"

namespace anet_runtime {
namespace micro {

class DecodeStateLut : public DecodeState {
 public:
  DecodeStateLut() = delete;

  DecodeStateLut(const AnetRuntimeContext* context, MicroProfilerInterface* profiler)
      : DecodeState(context, profiler) {}

  virtual AnetRuntimeStatus Setup(const AnetRuntimeTensor& input,
                             const AnetRuntimeTensor& ancillary,
                             const AnetRuntimeTensor& output) override;
  virtual AnetRuntimeStatus Decode(const AnetRuntimeEvalTensor& input,
                              const AnetRuntimeEvalTensor& ancillary,
                              const AnetRuntimeEvalTensor& output) override;

 protected:
  // LUT compression constants
  static constexpr size_t kMaxBitWidth = 7;
  static constexpr size_t kMaxValueTableChannelStride = 128;

 private:
  // LUT Decode Common Metadata constants
  static constexpr size_t kDcmVersionOffset = 4;
  static constexpr size_t kDcmParamsOffset = 5;
  static constexpr uint8_t kDcmParamsBitWidthMask = 0x07;
  static constexpr size_t kDcmValueTableStrideOffset = 6;

 protected:
  virtual ~DecodeStateLut() = default;

  template <typename T>
  T* DecompressToBuffer(void* buffer);

  // The width of the loads the int8 fast paths make from the indices, which
  // the indices must be aligned for.
  size_t IndexLoadBytes(AnetRuntimeType output_type) const;

  // optimized C++ for INT8, use_alt_axis == false
  void DecompressToBufferWidth4_16(int8_t* buffer);
  void DecompressToBufferWidth3_32(int8_t* buffer);
  void DecompressToBufferWidth2_16(int8_t* buffer);

  // generic C++ for any bit width and value table type
  template <typename T>
  void DecompressToBufferWidthAny(T* buffer);

  // Optimized C++ table index fetch
  inline size_t GetNextTableIndexWidth7(const size_t current_offset);
  inline size_t GetNextTableIndexWidth6(const size_t current_offset);
  inline size_t GetNextTableIndexWidth5(const size_t current_offset);
  inline size_t GetNextTableIndexWidth4(const size_t current_offset);
  inline size_t GetNextTableIndexWidth3(const size_t current_offset);
  inline size_t GetNextTableIndexWidth2(const size_t current_offset);
  inline size_t GetNextTableIndexWidth1(const size_t current_offset);

 protected:
  const uint8_t* compressed_indices_ = nullptr;
  size_t count_indices_ = 0;
  size_t num_channels_ = 1;
  size_t elements_per_channel_ = 0;         // computed from use_alternate_axis_
  const void* value_table_ = nullptr;       // Pointer into FlatBuffer values
  uint8_t value_table_channel_stride_ = 0;  // elements per channel
  uint8_t compressed_bit_width_ = 0;        // 1 to 7 bits
  bool use_alternate_axis_ = false;         // shape channel axis:
                                            // false = first, true = last

 private:
  ANET_RUNTIME_REMOVE_VIRTUAL_DELETE
};

}  // namespace micro

using micro::DecodeStateLut;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_DECODE_STATE_LUT_H_
