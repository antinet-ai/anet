#include "anet_runtime/micro/kernels/decode_state_huffman.h"

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_profiler.h"

namespace anet_runtime {
namespace micro {
AnetRuntimeStatus DecodeStateHuffman::Setup(const AnetRuntimeTensor& input,
                                       const AnetRuntimeTensor& ancillary,
                                       const AnetRuntimeTensor& output) {
  const uint8_t* const ancillary_data = GetTensorData<uint8_t>(&ancillary);
  if (ancillary_data[kDcmVersionOffset] != 1) {
    MicroPrintf("unsupported version %u", ancillary_data[kDcmVersionOffset]);
    return kAnetRuntimeError;
  }

  compressed_codewords_ = GetTensorData<uint32_t>(&input);
  count_codewords_ = NumElements(&output);
  huffman_tables_ = &ancillary_data[kDcmSizeInBytes];
  use_32bit_table_ =
      (ancillary_data[kDcmTableSizeOffset] & kDcmTableSize32BitsMask) != 0;
  initial_table_size_ =
      (ancillary_data[kDcmTableSizeOffset] & kDcmTableSizeInitialMask) >>
      kDcmTableSizeInitialShift;

  if (!use_32bit_table_) {
    ANET_RUNTIME_ENSURE_TYPES_EQ(const_cast<AnetRuntimeContext*>(context_), output.type,
                            kAnetRuntimeInt8);
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus DecodeStateHuffman::Decode(const AnetRuntimeEvalTensor& input,
                                        const AnetRuntimeEvalTensor& ancillary,
                                        const AnetRuntimeEvalTensor& output) {
  void* const buffer = const_cast<void*>(micro::GetTensorData<void>(&output));
  ANET_RUNTIME_DCHECK(buffer != nullptr);

  switch (output.type) {
    case kAnetRuntimeInt8:
      if (use_32bit_table_) {
        DecompressToBufferWith32BitTable(static_cast<int8_t*>(buffer));
      } else {
        DecompressToBufferWith16BitTable(static_cast<int8_t*>(buffer));
      }
      break;
    case kAnetRuntimeInt16:
      DecompressToBufferWith32BitTable(static_cast<int16_t*>(buffer));
      break;
    default:
      MicroPrintf("unsupported tensor type %s", AnetRuntimeTypeGetName(output.type));
      return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

void DecodeStateHuffman::DecompressToBufferWith16BitTable(int8_t* buffer) {
  ScopedMicroProfiler scoped_profiler(__func__, micro_profiler_);

  size_t remaining = count_codewords_;
  const size_t initial_table_size = initial_table_size_ + 1;
  const uint16_t* huffman_tables =
      static_cast<const uint16_t*>(huffman_tables_);
  uint32_t head_offset = 0;             // codewords bitstring state
  uint32_t head_hold = 0;               // codewords bitstring state
  const uint32_t* head_next = nullptr;  // codewords bitstring state
  uint16_t table_value = 0;

  InitNextBits(head_offset, head_hold, head_next);

  while (remaining--) {
    size_t last_used_bits = initial_table_size;
    uint32_t current_index =
        GetNextBits(last_used_bits, head_offset, head_hold, head_next);
    size_t table_offset = current_index;
    table_value = huffman_tables[table_offset];

    while (!(table_value & kTable16BitSymbolFoundMask)) {
      last_used_bits =
          ((table_value & kTable16BitCountMask) >> kTable16BitCountShift) + 1;
      current_index =
          GetNextBits(last_used_bits, head_offset, head_hold, head_next);
      const size_t next_table_offset = table_value & kTable16BitValueMask;
      table_offset += next_table_offset + current_index;
      table_value = huffman_tables[table_offset];
    }

    *buffer++ = table_value;

    const size_t symbol_residual_bits =
        (table_value & kTable16BitCountMask) >> kTable16BitCountShift;
    if (last_used_bits > symbol_residual_bits) {
      PutBackBits(last_used_bits - symbol_residual_bits, head_offset, head_hold,
                  head_next);
    }
  }
}

template <typename T>
void DecodeStateHuffman::DecompressToBufferWith32BitTable(T* buffer) {
  ScopedMicroProfiler scoped_profiler(__func__, micro_profiler_);

  size_t remaining = count_codewords_;
  const size_t initial_table_size = initial_table_size_ + 1;
  const uint32_t* huffman_tables =
      static_cast<const uint32_t*>(huffman_tables_);
  uint32_t head_offset = 0;             // codewords bitstring state
  uint32_t head_hold = 0;               // codewords bitstring state
  const uint32_t* head_next = nullptr;  // codewords bitstring state
  uint32_t table_value = 0;

  InitNextBits(head_offset, head_hold, head_next);

  while (remaining--) {
    size_t last_used_bits = initial_table_size;
    uint32_t current_index =
        GetNextBits(last_used_bits, head_offset, head_hold, head_next);
    size_t table_offset = current_index;
    table_value = huffman_tables[table_offset];

    while (!(table_value & kTable32BitSymbolFoundMask)) {
      last_used_bits =
          ((table_value & kTable32BitCountMask) >> kTable32BitCountShift) + 1;
      current_index =
          GetNextBits(last_used_bits, head_offset, head_hold, head_next);
      const size_t next_table_offset = table_value & kTable32BitValueMask;
      table_offset += next_table_offset + current_index;
      table_value = huffman_tables[table_offset];
    }

    *buffer++ = table_value;

    const size_t symbol_residual_bits =
        (table_value & kTable32BitCountMask) >> kTable32BitCountShift;
    if (last_used_bits > symbol_residual_bits) {
      PutBackBits(last_used_bits - symbol_residual_bits, head_offset, head_hold,
                  head_next);
    }
  }
}

template void DecodeStateHuffman::DecompressToBufferWith32BitTable<int8_t>(
    int8_t*);
template void DecodeStateHuffman::DecompressToBufferWith32BitTable<int16_t>(
    int16_t*);

}  // namespace micro
}  // namespace anet_runtime
