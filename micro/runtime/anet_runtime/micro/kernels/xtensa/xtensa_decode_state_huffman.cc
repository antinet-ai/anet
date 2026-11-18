#if defined(HIFI5)

#include "anet_runtime/micro/kernels/xtensa/xtensa_decode_state_huffman.h"

#include <cstddef>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_profiler.h"

namespace anet_runtime {
namespace micro {
AnetRuntimeStatus XtensaDecodeStateHuffman::Decode(const AnetRuntimeEvalTensor& input,
                                              const AnetRuntimeEvalTensor& ancillary,
                                              const AnetRuntimeEvalTensor& output) {
  void* const buffer = const_cast<void*>(micro::GetTensorData<void>(&output));
  ANET_RUNTIME_DCHECK(buffer != nullptr);

  switch (output.type) {
    case kAnetRuntimeInt8:
      if (use_32bit_table_) {
        Decompress32BitTable_Xtensa(static_cast<int8_t*>(buffer));
      } else {
        Decompress16BitTable_Xtensa(static_cast<int8_t*>(buffer));
      }
      break;
    case kAnetRuntimeInt16:
      Decompress32BitTable_Xtensa(static_cast<int16_t*>(buffer));
      break;
    default:
      MicroPrintf("unsupported tensor type %s", AnetRuntimeTypeGetName(output.type));
      return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

void XtensaDecodeStateHuffman::Decompress16BitTable_Xtensa(int8_t* buffer) {
  ScopedMicroProfiler scoped_profiler(__func__, micro_profiler_);

  size_t remaining = count_codewords_;
  const uint16_t* huffman_tables =
      static_cast<const uint16_t*>(huffman_tables_);
  const uint16_t* __restrict p_stream =
      reinterpret_cast<const uint16_t*>(compressed_codewords_);

  WAE_BITPTR(15);
  WAE_BITSUSED(1);
  // byte swap the preload half-word
  WAE_BITHEAD(p_stream[0] << 8 | p_stream[0] >> 8);
  WAE_SEARCHDONE(1);
  WAE_FIRST_TS(initial_table_size_);
  AE_VLDL16C(p_stream);

  while (remaining--) {
    xtbool complete = 0;
    unsigned long int symbol;

    while (!complete) {
      AE_VLDL16T(complete, symbol, huffman_tables);
      AE_VLDL16C(p_stream);
    }

    *buffer++ = symbol;
  }
}

template <typename T>
void XtensaDecodeStateHuffman::Decompress32BitTable_Xtensa(T* buffer) {
  ScopedMicroProfiler scoped_profiler(__func__, micro_profiler_);

  size_t remaining = count_codewords_;
  const uint32_t* huffman_tables =
      static_cast<const uint32_t*>(huffman_tables_);
  const uint16_t* __restrict p_stream =
      reinterpret_cast<const uint16_t*>(compressed_codewords_);

  WAE_BITPTR(15);
  WAE_BITSUSED(1);
  // byte swap the preload half-word
  WAE_BITHEAD(p_stream[0] << 8 | p_stream[0] >> 8);
  WAE_SEARCHDONE(1);
  WAE_FIRST_TS(initial_table_size_);
  AE_VLDL16C(p_stream);

  while (remaining--) {
    xtbool complete = 0;
    unsigned long int symbol;

    while (!complete) {
      AE_VLDL32T(complete, symbol, huffman_tables);
      AE_VLDL16C(p_stream);
    }

    *buffer++ = symbol;
  }
}

template void XtensaDecodeStateHuffman::Decompress32BitTable_Xtensa<int8_t>(
    int8_t*);
template void XtensaDecodeStateHuffman::Decompress32BitTable_Xtensa<int16_t>(
    int16_t*);

}  // namespace micro
}  // namespace anet_runtime

#endif  // defined(HIFI5)
