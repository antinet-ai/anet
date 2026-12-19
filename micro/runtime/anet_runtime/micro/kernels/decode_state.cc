#include "anet_runtime/micro/kernels/decode_state.h"

#include "anet_runtime/micro/kernels/decode_state_huffman.h"
#include "anet_runtime/micro/kernels/decode_state_lut.h"
#include "anet_runtime/micro/kernels/decode_state_prune.h"
#include "anet_runtime/micro/micro_context.h"
#include "anet_runtime/micro/micro_log.h"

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

AnetRuntimeStatus DecodeState::ValueBytesOf(AnetRuntimeType type,
                                            size_t* value_bytes) {
  switch (type) {
    case kAnetRuntimeBool:
    case kAnetRuntimeInt8:
      *value_bytes = 1;
      return kAnetRuntimeOk;
    case kAnetRuntimeInt16:
      *value_bytes = 2;
      return kAnetRuntimeOk;
    case kAnetRuntimeFloat32:
    case kAnetRuntimeInt32:
      *value_bytes = 4;
      return kAnetRuntimeOk;
    case kAnetRuntimeInt64:
      *value_bytes = 8;
      return kAnetRuntimeOk;
    default:
      MicroPrintf("unsupported tensor type %s", AnetRuntimeTypeGetName(type));
      return kAnetRuntimeError;
  }
}

size_t DecodeState::ReadBits(const uint8_t* bytes, size_t first_bit,
                             size_t bit_count) {
  size_t value = 0;
  for (size_t bit = first_bit; bit < first_bit + bit_count; ++bit) {
    value = (value << 1) | ((bytes[bit / 8] >> (7 - bit % 8)) & 1);
  }
  return value;
}

bool DecodeState::BytesAreBools(const uint8_t* bytes, size_t count) {
  for (size_t index = 0; index < count; ++index) {
    if (bytes[index] > 1) {
      return false;
    }
  }
  return true;
}

}  // namespace micro
}  // namespace anet_runtime
