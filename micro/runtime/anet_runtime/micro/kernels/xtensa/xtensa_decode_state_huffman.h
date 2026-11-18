#ifndef ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_DECODE_STATE_HUFFMAN_H_
#define ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_DECODE_STATE_HUFFMAN_H_

#include <cstdint>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/decode_state_huffman.h"

namespace anet_runtime {
namespace micro {
class XtensaDecodeStateHuffman : public DecodeStateHuffman {
 public:
  XtensaDecodeStateHuffman() = delete;

  XtensaDecodeStateHuffman(const AnetRuntimeContext* context,
                           MicroProfilerInterface* profiler)
      : DecodeStateHuffman(context, profiler) {}

  virtual AnetRuntimeStatus Decode(const AnetRuntimeEvalTensor& input,
                              const AnetRuntimeEvalTensor& ancillary,
                              const AnetRuntimeEvalTensor& output) override;

 protected:
  virtual ~XtensaDecodeStateHuffman() = default;

  template <typename T>
  void Decompress32BitTable_Xtensa(T* buffer);

  void Decompress16BitTable_Xtensa(int8_t* buffer);

 private:
  ANET_RUNTIME_REMOVE_VIRTUAL_DELETE
};

}  // namespace micro

using micro::XtensaDecodeStateHuffman;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_XTENSA_XTENSA_DECODE_STATE_HUFFMAN_H_
