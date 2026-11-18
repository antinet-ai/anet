#include "anet_runtime/micro/kernels/decode_state.h"

#include "anet_runtime/micro/kernels/decode_state_huffman.h"
#include "anet_runtime/micro/kernels/decode_state_lut.h"
#include "anet_runtime/micro/kernels/decode_state_prune.h"
#include "anet_runtime/micro/micro_context.h"

#ifdef HIFI5
#include "anet_runtime/micro/kernels/xtensa/xtensa_decode_state_huffman.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa_decode_state_lut.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa_decode_state_prune.h"
#endif  // HIFI5

namespace anet_runtime {
namespace micro {
DecodeState* DecodeState::CreateDecodeStateLUT(
    const AnetRuntimeContext* context, MicroProfilerInterface* profiler) {
  MicroContext* const micro_context = GetMicroContext(context);
#ifdef HIFI5
  constexpr size_t kBufferSize = sizeof(XtensaDecodeStateLut);
#else
  constexpr size_t kBufferSize = sizeof(DecodeStateLut);
#endif  // HIFI5
  void* buffer = micro_context->AllocatePersistentBuffer(kBufferSize);
  if (buffer == nullptr) {
    return nullptr;
  }
#ifdef HIFI5
  DecodeState* dsp = new (buffer) XtensaDecodeStateLut(context, profiler);
#else
  DecodeState* dsp = new (buffer) DecodeStateLut(context, profiler);
#endif  // HIFI5

  return dsp;
}

DecodeState* DecodeState::CreateDecodeStatePrune(
    const AnetRuntimeContext* context, MicroProfilerInterface* profiler) {
  MicroContext* const micro_context = GetMicroContext(context);
#ifdef HIFI5
  constexpr size_t kBufferSize = sizeof(XtensaDecodeStatePrune);
#else
  constexpr size_t kBufferSize = sizeof(DecodeStatePrune);
#endif  // HIFI5
  void* buffer = micro_context->AllocatePersistentBuffer(kBufferSize);
  if (buffer == nullptr) {
    return nullptr;
  }
#ifdef HIFI5
  DecodeState* dsp = new (buffer) XtensaDecodeStatePrune(context, profiler);
#else
  DecodeState* dsp = new (buffer) DecodeStatePrune(context, profiler);
#endif  // HIFI5
  return dsp;
}

DecodeState* DecodeState::CreateDecodeStateHuffman(
    const AnetRuntimeContext* context, MicroProfilerInterface* profiler) {
  MicroContext* const micro_context = GetMicroContext(context);
#ifdef HIFI5
  constexpr size_t kBufferSize = sizeof(XtensaDecodeStateHuffman);
#else
  constexpr size_t kBufferSize = sizeof(DecodeStateHuffman);
#endif  // HIFI5
  void* buffer = micro_context->AllocatePersistentBuffer(kBufferSize);
  if (buffer == nullptr) {
    return nullptr;
  }
#ifdef HIFI5
  DecodeState* dsp = new (buffer) XtensaDecodeStateHuffman(context, profiler);
#else
  DecodeState* dsp = new (buffer) DecodeStateHuffman(context, profiler);
#endif  // HIFI5
  return dsp;
}

}  // namespace micro
}  // namespace anet_runtime
