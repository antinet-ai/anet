#ifndef ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_DECODE_STATE_PRUNE_H_
#define ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_DECODE_STATE_PRUNE_H_

#include <cstdint>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/decode_state_prune.h"

namespace anet_runtime {
namespace micro {
class XtensaDecodeStatePrune : public DecodeStatePrune {
 public:
  XtensaDecodeStatePrune() = delete;

  XtensaDecodeStatePrune(const AnetRuntimeContext* context,
                         MicroProfilerInterface* profiler)
      : DecodeStatePrune(context, profiler) {}

  virtual AnetRuntimeStatus Decode(const AnetRuntimeEvalTensor& input,
                              const AnetRuntimeEvalTensor& ancillary,
                              const AnetRuntimeEvalTensor& output) override;

 protected:
  virtual ~XtensaDecodeStatePrune() = default;

  void DecompressToBufferInt8_Xtensa(void* buffer);
  void DecompressToBufferPerChannelInt8_Xtensa(void* buffer);
  void DecompressToBufferPerChannelAltAxisInt8_Xtensa(void* buffer);
  void DecompressToBufferInt16_Xtensa(void* buffer);

 private:
  ANET_RUNTIME_REMOVE_VIRTUAL_DELETE
};

}  // namespace micro

using micro::XtensaDecodeStatePrune;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_DECODE_STATE_PRUNE_H_
