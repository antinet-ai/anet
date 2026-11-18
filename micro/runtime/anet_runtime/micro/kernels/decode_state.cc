#include "anet_runtime/micro/kernels/decode_state.h"

#include "anet_runtime/micro/kernels/decode_state_huffman.h"
#include "anet_runtime/micro/kernels/decode_state_lut.h"
#include "anet_runtime/micro/kernels/decode_state_prune.h"
#include "anet_runtime/micro/micro_context.h"

namespace anet_runtime {
namespace micro {
DecodeState* DecodeState::CreateDecodeStateLUT(
    const AnetRuntimeContext* context, MicroProfilerInterface* profiler) {
  MicroContext* const micro_context = GetMicroContext(context);
  void* buffer =
      micro_context->AllocatePersistentBuffer(sizeof(DecodeStateLut));
  if (buffer == nullptr) {
    return nullptr;
  }
  DecodeState* dsp = new (buffer) DecodeStateLut(context, profiler);

  return dsp;
}

DecodeState* DecodeState::CreateDecodeStatePrune(
    const AnetRuntimeContext* context, MicroProfilerInterface* profiler) {
  MicroContext* const micro_context = GetMicroContext(context);
  void* buffer =
      micro_context->AllocatePersistentBuffer(sizeof(DecodeStatePrune));
  if (buffer == nullptr) {
    return nullptr;
  }
  DecodeState* dsp = new (buffer) DecodeStatePrune(context, profiler);

  return dsp;
}

DecodeState* DecodeState::CreateDecodeStateHuffman(
    const AnetRuntimeContext* context, MicroProfilerInterface* profiler) {
  MicroContext* const micro_context = GetMicroContext(context);
  void* buffer =
      micro_context->AllocatePersistentBuffer(sizeof(DecodeStateHuffman));
  if (buffer == nullptr) {
    return nullptr;
  }
  DecodeState* dsp = new (buffer) DecodeStateHuffman(context, profiler);

  return dsp;
}

}  // namespace micro
}  // namespace anet_runtime
