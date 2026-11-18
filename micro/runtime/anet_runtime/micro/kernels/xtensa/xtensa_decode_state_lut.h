#ifndef ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_DECODE_STATE_LUT_H_
#define ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_DECODE_STATE_LUT_H_

#include <cstdint>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/decode_state_lut.h"

namespace anet_runtime {
namespace micro {
class XtensaDecodeStateLut : public DecodeStateLut {
 public:
  XtensaDecodeStateLut() = delete;

  XtensaDecodeStateLut(const AnetRuntimeContext* context,
                       MicroProfilerInterface* profiler)
      : DecodeStateLut(context, profiler) {}

  virtual AnetRuntimeStatus Decode(const AnetRuntimeEvalTensor& input,
                              const AnetRuntimeEvalTensor& ancillary,
                              const AnetRuntimeEvalTensor& output) override;

 protected:
  virtual ~XtensaDecodeStateLut() = default;

  void DecompressToBuffer(int8_t* buffer);

  void DecompressToBufferWidth4_Xtensa(int8_t* buffer);
  void DecompressToBufferWidth3_Xtensa(int8_t* buffer);
  void DecompressToBufferWidth2_Xtensa(int8_t* buffer);

  void DecompressToBufferWidthAnyInt8_Xtensa(int8_t* buffer);
  void DecompressToBufferWidthAnyInt16_Xtensa(int16_t* buffer);
  void DecompressToBufferWidthAnyInt32_Xtensa(int32_t* buffer);
  void DecompressToBufferWidthAnyInt64_Xtensa(int64_t* buffer);

 private:
  ANET_RUNTIME_REMOVE_VIRTUAL_DELETE
};

}  // namespace micro

using micro::XtensaDecodeStateLut;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_DECODE_STATE_LUT_H_
