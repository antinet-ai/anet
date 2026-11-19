#ifndef ANET_RUNTIME_MICRO_KERNELS_DECODE_STATE_H_
#define ANET_RUNTIME_MICRO_KERNELS_DECODE_STATE_H_

#include <cstddef>
#include <cstdint>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_profiler_interface.h"

namespace anet_runtime {
namespace micro {

class DecodeState {
 public:
  DecodeState() = delete;

  DecodeState(const AnetRuntimeContext* context, MicroProfilerInterface* profiler)
      : context_(context), micro_profiler_(profiler) {}

  virtual AnetRuntimeStatus Setup(const AnetRuntimeTensor& input,
                             const AnetRuntimeTensor& ancillary,
                             const AnetRuntimeTensor& output) = 0;
  virtual AnetRuntimeStatus Decode(const AnetRuntimeEvalTensor& input,
                              const AnetRuntimeEvalTensor& ancillary,
                              const AnetRuntimeEvalTensor& output) = 0;

  static DecodeState* CreateDecodeStateLUT(const AnetRuntimeContext* context,
                                           MicroProfilerInterface* profiler);
  static DecodeState* CreateDecodeStatePrune(const AnetRuntimeContext* context,
                                             MicroProfilerInterface* profiler);
  static DecodeState* CreateDecodeStateHuffman(
      const AnetRuntimeContext* context, MicroProfilerInterface* profiler);

  static uint8_t Type(const AnetRuntimeTensor& ancillary) {
    return GetTensorData<uint8_t>(&ancillary)[kDcmDecodeTypeOffset];
  }

  static uint8_t Type(const AnetRuntimeEvalTensor& ancillary) {
    return micro::GetTensorData<uint8_t>(&ancillary)[kDcmDecodeTypeOffset];
  }

  static uint8_t Version(const AnetRuntimeTensor& ancillary) {
    return GetTensorData<uint8_t>(&ancillary)[kDcmVersionOffset];
  }

  static uint8_t Version(const AnetRuntimeEvalTensor& ancillary) {
    return micro::GetTensorData<uint8_t>(&ancillary)[kDcmVersionOffset];
  }

 protected:
  virtual ~DecodeState() = default;

  // The bytes one value takes in a value table and in the output, for the types
  // the lookup table and prune decoders write; any other type is an error.
  static AnetRuntimeStatus ValueBytesOf(AnetRuntimeType type, size_t* value_bytes);

  // Decoders read tensor data in place as wider types, which a model's constant
  // data need not be aligned for.
  static bool IsAlignedTo(const void* data, size_t alignment) {
    return reinterpret_cast<uintptr_t>(data) % alignment == 0;
  }

  // Reads `bit_count` bits starting `first_bit` bits into `bytes`, most
  // significant bit of each byte first, as every decoder packs its stream.
  static size_t ReadBits(const uint8_t* bytes, size_t first_bit,
                         size_t bit_count);

  // A bool holding anything but 0 or 1 is undefined when it is read.
  static bool BytesAreBools(const uint8_t* bytes, size_t count);

  // Decode Common Metadata constants
 public:
  static constexpr uint8_t kDcmTypeLUT = 0;
  static constexpr uint8_t kDcmTypeHuffman = 1;
  static constexpr uint8_t kDcmTypePrune = 2;
  static constexpr uint8_t kDcmTypeCustomFirst = 128;
  static constexpr uint8_t kDcmTypeCustomLast = 255;

  static constexpr size_t kDcmSizeInBytes = 16;

 private:
  static constexpr size_t kDcmDecodeTypeOffset = 0;
  static constexpr size_t kDcmVersionOffset = 1;

  // DecodeState vars
 protected:
  const AnetRuntimeContext* context_;
  MicroProfilerInterface* micro_profiler_;

 private:
  ANET_RUNTIME_REMOVE_VIRTUAL_DELETE
};

}  // namespace micro

using micro::DecodeState;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_DECODE_STATE_H_
