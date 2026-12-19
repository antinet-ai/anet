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

  AnetRuntimeContext* const context = const_cast<AnetRuntimeContext*>(context_);
  if (!use_32bit_table_) {
    ANET_RUNTIME_ENSURE_TYPES_EQ(context, output.type, kAnetRuntimeInt8);
  } else {
    ANET_RUNTIME_ENSURE(context, output.type == kAnetRuntimeInt8 ||
                                     output.type == kAnetRuntimeInt16);
  }

  // Decode follows the codewords through the tables without a check, so every
  // step it will take is walked here once: each table entry it reads must lie
  // in the table and each codeword bit in the encoded tensor (specs/0076, FUP-4).
  const size_t table_entry_bytes =
      use_32bit_table_ ? sizeof(uint32_t) : sizeof(uint16_t);
  ANET_RUNTIME_ENSURE(context, IsAlignedTo(huffman_tables_, table_entry_bytes));
  ANET_RUNTIME_ENSURE(context, IsAlignedTo(compressed_codewords_, sizeof(uint32_t)));
  const size_t table_entries =
      (ancillary.bytes - kDcmSizeInBytes) / table_entry_bytes;
  // Decode reads the codewords a whole 32-bit word at a time.
  const size_t codeword_bits = input.bytes / sizeof(uint32_t) * 32;
  const uint8_t* const codeword_bytes = GetTensorData<uint8_t>(&input);
  if (use_32bit_table_) {
    ANET_RUNTIME_ENSURE(
        context, CodewordsStayInBounds<uint32_t>(
                     codeword_bytes, codeword_bits, table_entries,
                     kTable32BitSymbolFoundMask, kTable32BitCountMask,
                     kTable32BitCountShift, kTable32BitValueMask));
  } else {
    ANET_RUNTIME_ENSURE(
        context, CodewordsStayInBounds<uint16_t>(
                     codeword_bytes, codeword_bits, table_entries,
                     kTable16BitSymbolFoundMask, kTable16BitCountMask,
                     kTable16BitCountShift, kTable16BitValueMask));
  }

  return kAnetRuntimeOk;
}

template <typename TableEntry>
bool DecodeStateHuffman::CodewordsStayInBounds(
    const uint8_t* codeword_bytes, size_t codeword_bits, size_t table_entries,
    uint32_t symbol_found_mask, uint32_t count_mask, size_t count_shift,
    uint32_t value_mask) const {
  const TableEntry* const huffman_tables =
      static_cast<const TableEntry*>(huffman_tables_);
  // Mirrors DecompressToBufferWith16BitTable and ...32BitTable step for step,
  // with the bit position standing in for their word-at-a-time reader.
  size_t bit_position = 0;
  for (size_t symbol = 0; symbol < count_codewords_; ++symbol) {
    size_t last_used_bits = initial_table_size_ + 1;
    if (last_used_bits > codeword_bits - bit_position) {
      return false;
    }
    size_t table_offset = ReadBits(codeword_bytes, bit_position, last_used_bits);
    bit_position += last_used_bits;
    if (table_offset >= table_entries) {
      return false;
    }
    uint32_t table_value = huffman_tables[table_offset];

    while ((table_value & symbol_found_mask) == 0) {
      last_used_bits = ((table_value & count_mask) >> count_shift) + 1;
      if (last_used_bits > codeword_bits - bit_position) {
        return false;
      }
      const size_t current_index =
          ReadBits(codeword_bytes, bit_position, last_used_bits);
      bit_position += last_used_bits;
      table_offset += (table_value & value_mask) + current_index;
      if (table_offset >= table_entries) {
        return false;
      }
      table_value = huffman_tables[table_offset];
    }

    const size_t symbol_residual_bits = (table_value & count_mask) >> count_shift;
    if (last_used_bits > symbol_residual_bits) {
      bit_position -= last_used_bits - symbol_residual_bits;
    }
  }
  return true;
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
