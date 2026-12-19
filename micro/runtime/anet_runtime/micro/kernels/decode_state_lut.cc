#include "anet_runtime/micro/kernels/decode_state_lut.h"

#include <cstddef>
#include <type_traits>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_profiler.h"

namespace anet_runtime {
namespace micro {
AnetRuntimeStatus DecodeStateLut::Setup(const AnetRuntimeTensor& input,
                                   const AnetRuntimeTensor& ancillary,
                                   const AnetRuntimeTensor& output) {
  const uint8_t* const ancillary_data = GetTensorData<uint8_t>(&ancillary);
  if (ancillary_data[kDcmVersionOffset] != 1) {
    MicroPrintf("unsupported version %u", ancillary_data[kDcmVersionOffset]);
    return kAnetRuntimeError;
  }

  // resolve num_channels_ and use_alternate_axis_
  if (output.quantization.type == kAnetRuntimeAffineQuantization &&
      output.quantization.params != nullptr) {
    const AnetRuntimeAffineQuantization* quantization =
        reinterpret_cast<AnetRuntimeAffineQuantization*>(output.quantization.params);
    num_channels_ = quantization->scale->size;
    if ((quantization->quantized_dimension == output.dims->size - 1) &&
        num_channels_ > 1) {
      use_alternate_axis_ = true;
    } else if (quantization->quantized_dimension != 0) {
      MicroPrintf("unsupported quantization axis %u",
                  quantization->quantized_dimension);
      return kAnetRuntimeError;
    }
  }

  AnetRuntimeContext* const context = const_cast<AnetRuntimeContext*>(context_);
  compressed_indices_ = GetTensorData<uint8_t>(&input);
  count_indices_ = NumElements(&output);
  ANET_RUNTIME_ENSURE(context, num_channels_ > 0);
  ANET_RUNTIME_ENSURE_EQ(context, count_indices_ % num_channels_, 0);
  elements_per_channel_ =
      use_alternate_axis_ ? 1 : count_indices_ / num_channels_;
  value_table_ = &ancillary_data[kDcmSizeInBytes];
  value_table_channel_stride_ = ancillary_data[kDcmValueTableStrideOffset];
  compressed_bit_width_ =
      ancillary_data[kDcmParamsOffset] & kDcmParamsBitWidthMask;

  // The tables, the indices and every index must fit the tensors they sit in,
  // because Decode reads them without a check (specs/0076, FUP-4).
  ANET_RUNTIME_ENSURE(context, compressed_bit_width_ >= 1);
  size_t value_bytes = 0;
  ANET_RUNTIME_ENSURE_OK(context, ValueBytesOf(output.type, &value_bytes));
  const uint64_t table_bytes = static_cast<uint64_t>(num_channels_) *
                               value_table_channel_stride_ * value_bytes;
  ANET_RUNTIME_ENSURE(context, table_bytes <= ancillary.bytes - kDcmSizeInBytes);
  ANET_RUNTIME_ENSURE(context, IsAlignedTo(value_table_, value_bytes));
  if (output.type == kAnetRuntimeBool) {
    ANET_RUNTIME_ENSURE(context,
                        BytesAreBools(static_cast<const uint8_t*>(value_table_),
                                      static_cast<size_t>(table_bytes)));
  }
  const uint64_t index_bytes =
      (static_cast<uint64_t>(count_indices_) * compressed_bit_width_ + 7) / 8;
  ANET_RUNTIME_ENSURE(context, index_bytes <= input.bytes);
  ANET_RUNTIME_ENSURE(context,
                      IsAlignedTo(compressed_indices_, IndexLoadBytes(output.type)));
  for (size_t element = 0; element < count_indices_; ++element) {
    const size_t index = ReadBits(compressed_indices_,
                                  element * compressed_bit_width_,
                                  compressed_bit_width_);
    ANET_RUNTIME_ENSURE(context, index < value_table_channel_stride_);
  }

  return kAnetRuntimeOk;
}

size_t DecodeStateLut::IndexLoadBytes(AnetRuntimeType output_type) const {
  if (output_type != kAnetRuntimeInt8 || use_alternate_axis_) {
    return 1;
  }
  switch (compressed_bit_width_) {
    case 4:
      return sizeof(uint64_t);
    case 3:
    case 2:
      return sizeof(uint32_t);
    default:
      return 1;
  }
}

AnetRuntimeStatus DecodeStateLut::Decode(const AnetRuntimeEvalTensor& input,
                                    const AnetRuntimeEvalTensor& ancillary,
                                    const AnetRuntimeEvalTensor& output) {
  void* const buffer = const_cast<void*>(micro::GetTensorData<void>(&output));
  ANET_RUNTIME_DCHECK(buffer != nullptr);

  switch (output.type) {
    case kAnetRuntimeBool:
      DecompressToBuffer<bool>(buffer);
      break;
    case kAnetRuntimeFloat32:
      DecompressToBuffer<float>(buffer);
      break;
    case kAnetRuntimeInt8:
      DecompressToBuffer<int8_t>(buffer);
      break;
    case kAnetRuntimeInt16:
      DecompressToBuffer<int16_t>(buffer);
      break;
    case kAnetRuntimeInt32:
      DecompressToBuffer<int32_t>(buffer);
      break;
    case kAnetRuntimeInt64:
      DecompressToBuffer<int64_t>(buffer);
      break;
    default:
      MicroPrintf("unsupported tensor type %s", AnetRuntimeTypeGetName(output.type));
      return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

template <typename T>
T* DecodeStateLut::DecompressToBuffer(void* buffer) {
  ANET_RUNTIME_DCHECK(compressed_bit_width_ <= kMaxBitWidth);
  ANET_RUNTIME_DCHECK(compressed_bit_width_ > 0);

  if constexpr (std::is_same_v<T, int8_t>) {
    if (!use_alternate_axis_) {
      if (compressed_bit_width_ == 4) {
        DecompressToBufferWidth4_16(static_cast<int8_t*>(buffer));
        return static_cast<T*>(buffer);
      } else if (compressed_bit_width_ == 3) {
        DecompressToBufferWidth3_32(static_cast<int8_t*>(buffer));
        return static_cast<T*>(buffer);
      } else if (compressed_bit_width_ == 2) {
        DecompressToBufferWidth2_16(static_cast<int8_t*>(buffer));
        return static_cast<T*>(buffer);
      }
    }
  }
  DecompressToBufferWidthAny<T>(static_cast<T*>(buffer));

  return static_cast<T*>(buffer);
}

template bool* DecodeStateLut::DecompressToBuffer<bool>(void*);
template float* DecodeStateLut::DecompressToBuffer<float>(void*);
template int8_t* DecodeStateLut::DecompressToBuffer<int8_t>(void*);
template int16_t* DecodeStateLut::DecompressToBuffer<int16_t>(void*);
template int32_t* DecodeStateLut::DecompressToBuffer<int32_t>(void*);
template int64_t* DecodeStateLut::DecompressToBuffer<int64_t>(void*);

void DecodeStateLut::DecompressToBufferWidth4_16(int8_t* buffer) {
  ScopedMicroProfiler scoped_profiler(__func__, micro_profiler_);

  const size_t stride = value_table_channel_stride_;
  const uint8_t* value_table = static_cast<const uint8_t*>(value_table_);
  const size_t max_count = elements_per_channel_;
  size_t current_offset = 0;

  for (size_t channel = 0; channel < num_channels_; channel++) {
    size_t count = max_count;

    // process elements at start of channel up to next uint64_t alignment of
    // compressed_indices_
    while (count > 0 && (current_offset & 0x0F)) {
      const size_t index = GetNextTableIndexWidth4(current_offset++);
      *buffer++ = value_table[index];
      count -= 1;
    }

    // process elements in current channel in groups of 16
    if (count >= 16) {
      const uint64_t* indices = reinterpret_cast<const uint64_t*>(
          &compressed_indices_[current_offset >> 1]);

      while (count >= 16) {
        count -= 16;
        uint64_t index = *indices++;
        uint64_t value, value2;

        value = static_cast<uint64_t>(value_table[(index >> 4) & 0x0F]);
        value |= static_cast<uint64_t>(value_table[index & 0x0F]) << 8;
        value |= static_cast<uint64_t>(value_table[(index >> 12) & 0x0F]) << 16;
        value |= static_cast<uint64_t>(value_table[(index >> 8) & 0x0F]) << 24;
        value |= static_cast<uint64_t>(value_table[(index >> 20) & 0x0F]) << 32;
        value |= static_cast<uint64_t>(value_table[(index >> 16) & 0x0F]) << 40;
        value |= static_cast<uint64_t>(value_table[(index >> 28) & 0x0F]) << 48;
        value |= static_cast<uint64_t>(value_table[(index >> 24) & 0x0F]) << 56;

        *reinterpret_cast<uint64_t*>(buffer) = value;

        value2 = static_cast<uint64_t>(value_table[(index >> 36) & 0x0F]);
        value2 |= static_cast<uint64_t>(value_table[(index >> 32) & 0x0F]) << 8;
        value2 |= static_cast<uint64_t>(value_table[(index >> 44) & 0x0F])
                  << 16;
        value2 |= static_cast<uint64_t>(value_table[(index >> 40) & 0x0F])
                  << 24;
        value2 |= static_cast<uint64_t>(value_table[(index >> 52) & 0x0F])
                  << 32;
        value2 |= static_cast<uint64_t>(value_table[(index >> 48) & 0x0F])
                  << 40;
        value2 |= static_cast<uint64_t>(value_table[(index >> 60) & 0x0F])
                  << 48;
        value2 |= static_cast<uint64_t>(value_table[(index >> 56) & 0x0F])
                  << 56;

        *reinterpret_cast<uint64_t*>(buffer + 8) = value2;

        buffer += 16;
      }

      current_offset =
          (reinterpret_cast<const uint8_t*>(indices) - compressed_indices_)
          << 1;
    }

    // process remaining elements in current channel
    while (count > 0) {
      count -= 1;
      const size_t index = GetNextTableIndexWidth4(current_offset++);
      *buffer++ = value_table[index];
    }

    value_table += stride;
  }
}

void DecodeStateLut::DecompressToBufferWidth2_16(int8_t* buffer) {
  ScopedMicroProfiler scoped_profiler(__func__, micro_profiler_);

  const size_t stride = value_table_channel_stride_;
  const uint8_t* value_table = static_cast<const uint8_t*>(value_table_);
  const size_t max_count = elements_per_channel_;
  size_t current_offset = 0;

  for (size_t channel = 0; channel < num_channels_; channel++) {
    size_t count = max_count;

    // process elements at start of channel up to next uint32_t alignment of
    // compressed_indices_
    while (count > 0 && (current_offset & 0x0F)) {
      const size_t index = GetNextTableIndexWidth2(current_offset++);
      *buffer++ = value_table[index];
      count -= 1;
    }

    // process elements in current channel in groups of 16
    if (count >= 16) {
      const uint32_t* indices = reinterpret_cast<const uint32_t*>(
          &compressed_indices_[current_offset >> 2]);

      while (count >= 16) {
        count -= 16;
        uint32_t index = *indices++;
        uint64_t value, value2;

        value = static_cast<uint64_t>(value_table[(index >> 6) & 0x03]);
        value |= static_cast<uint64_t>(value_table[(index >> 4) & 0x03]) << 8;
        value |= static_cast<uint64_t>(value_table[(index >> 2) & 0x03]) << 16;
        value |= static_cast<uint64_t>(value_table[index & 0x03]) << 24;
        value |= static_cast<uint64_t>(value_table[(index >> 14) & 0x03]) << 32;
        value |= static_cast<uint64_t>(value_table[(index >> 12) & 0x03]) << 40;
        value |= static_cast<uint64_t>(value_table[(index >> 10) & 0x03]) << 48;
        value |= static_cast<uint64_t>(value_table[(index >> 8) & 0x03]) << 56;

        *reinterpret_cast<uint64_t*>(buffer) = value;

        value2 = static_cast<uint64_t>(value_table[(index >> 22) & 0x03]);
        value2 |= static_cast<uint64_t>(value_table[(index >> 20) & 0x03]) << 8;
        value2 |= static_cast<uint64_t>(value_table[(index >> 18) & 0x03])
                  << 16;
        value2 |= static_cast<uint64_t>(value_table[(index >> 16) & 0x03])
                  << 24;
        value2 |= static_cast<uint64_t>(value_table[(index >> 30) & 0x03])
                  << 32;
        value2 |= static_cast<uint64_t>(value_table[(index >> 28) & 0x03])
                  << 40;
        value2 |= static_cast<uint64_t>(value_table[(index >> 26) & 0x03])
                  << 48;
        value2 |= static_cast<uint64_t>(value_table[(index >> 24) & 0x03])
                  << 56;

        *reinterpret_cast<uint64_t*>(buffer + 8) = value2;

        buffer += 16;
      }

      current_offset =
          (reinterpret_cast<const uint8_t*>(indices) - compressed_indices_)
          << 2;
    }

    // process remaining elements in current channel
    while (count > 0) {
      count -= 1;
      const size_t index = GetNextTableIndexWidth2(current_offset++);
      *buffer++ = value_table[index];
    }

    value_table += stride;
  }
}

void DecodeStateLut::DecompressToBufferWidth3_32(int8_t* buffer) {
  ScopedMicroProfiler scoped_profiler(__func__, micro_profiler_);

  const size_t stride = value_table_channel_stride_;
  const uint8_t* value_table = static_cast<const uint8_t*>(value_table_);
  const size_t max_count = elements_per_channel_;
  size_t current_offset = 0;

  for (size_t channel = 0; channel < num_channels_; channel++) {
    size_t count = max_count;

    // process elements at start of channel up to next uint32_t alignment of
    // compressed_indices_
    while (count > 0 && (current_offset & 0x1F)) {
      const size_t index = GetNextTableIndexWidth3(current_offset++);
      *buffer++ = value_table[index];
      count -= 1;
    }

    // process elements in current channel in groups of 32
    if (count >= 32) {
      const uint32_t* indices = reinterpret_cast<const uint32_t*>(
          &compressed_indices_[(current_offset >> 5) * 12]);

      while (count >= 32) {
        count -= 32;
        uint32_t index0 = *indices++;
        uint32_t index1 = *indices++;
        uint32_t index2 = *indices++;
        uint64_t value, value2;

        value = static_cast<uint64_t>(value_table[(index0 >> 5) & 0x07]);
        value |= static_cast<uint64_t>(value_table[(index0 >> 2) & 0x07]) << 8;
        value |=
            static_cast<uint64_t>(
                value_table[((index0 << 1) & 0b110) | ((index0 >> 15) & 0b1)])
            << 16;
        value |= static_cast<uint64_t>(value_table[(index0 >> 12) & 0x07])
                 << 24;
        value |= static_cast<uint64_t>(value_table[(index0 >> 9) & 0x07]) << 32;
        value |=
            static_cast<uint64_t>(
                value_table[((index0 >> 6) & 0b100) | ((index0 >> 22) & 0b11)])
            << 40;
        value |= static_cast<uint64_t>(value_table[(index0 >> 19) & 0x07])
                 << 48;
        value |= static_cast<uint64_t>(value_table[(index0 >> 16) & 0x07])
                 << 56;

        *reinterpret_cast<uint64_t*>(buffer) = value;

        value2 = static_cast<uint64_t>(value_table[(index0 >> 29) & 0x07]);
        value2 |= static_cast<uint64_t>(value_table[(index0 >> 26) & 0x07])
                  << 8;
        value2 |=
            static_cast<uint64_t>(
                value_table[((index0 >> 23) & 0b110) | ((index1 >> 7) & 0b1)])
            << 16;
        value2 |= static_cast<uint64_t>(value_table[(index1 >> 4) & 0x07])
                  << 24;
        value2 |= static_cast<uint64_t>(value_table[(index1 >> 1) & 0x07])
                  << 32;
        value2 |=
            static_cast<uint64_t>(
                value_table[((index1 << 2) & 0b100) | ((index1 >> 14) & 0b11)])
            << 40;
        value2 |= static_cast<uint64_t>(value_table[(index1 >> 11) & 0x07])
                  << 48;
        value2 |= static_cast<uint64_t>(value_table[(index1 >> 8) & 0x07])
                  << 56;

        *reinterpret_cast<uint64_t*>(buffer + 8) = value2;

        value = static_cast<uint64_t>(value_table[(index1 >> 21) & 0x07]);
        value |= static_cast<uint64_t>(value_table[(index1 >> 18) & 0x07]) << 8;
        value |=
            static_cast<uint64_t>(
                value_table[((index1 >> 15) & 0b110) | ((index1 >> 31) & 0b1)])
            << 16;
        value |= static_cast<uint64_t>(value_table[(index1 >> 28) & 0x07])
                 << 24;
        value |= static_cast<uint64_t>(value_table[(index1 >> 25) & 0x07])
                 << 32;
        value |=
            static_cast<uint64_t>(
                value_table[((index1 >> 22) & 0b100) | ((index2 >> 6) & 0b11)])
            << 40;
        value |= static_cast<uint64_t>(value_table[(index2 >> 3) & 0x07]) << 48;
        value |= static_cast<uint64_t>(value_table[(index2 >> 0) & 0x07]) << 56;

        *reinterpret_cast<uint64_t*>(buffer + 16) = value;

        value2 = static_cast<uint64_t>(value_table[(index2 >> 13) & 0x07]);
        value2 |= static_cast<uint64_t>(value_table[(index2 >> 10) & 0x07])
                  << 8;
        value2 |=
            static_cast<uint64_t>(
                value_table[((index2 >> 7) & 0b110) | ((index2 >> 23) & 0b1)])
            << 16;
        value2 |= static_cast<uint64_t>(value_table[(index2 >> 20) & 0x07])
                  << 24;
        value2 |= static_cast<uint64_t>(value_table[(index2 >> 17) & 0x07])
                  << 32;
        value2 |=
            static_cast<uint64_t>(
                value_table[((index2 >> 14) & 0b100) | ((index2 >> 30) & 0b11)])
            << 40;
        value2 |= static_cast<uint64_t>(value_table[(index2 >> 27) & 0x07])
                  << 48;
        value2 |= static_cast<uint64_t>(value_table[(index2 >> 24) & 0x07])
                  << 56;

        *reinterpret_cast<uint64_t*>(buffer + 24) = value2;

        buffer += 32;
        current_offset += 32;
      }
    }

    // process remaining elements in current channel
    while (count > 0) {
      count -= 1;
      const size_t index = GetNextTableIndexWidth3(current_offset++);
      *buffer++ = value_table[index];
    }

    value_table += stride;
  }
}

// TODO(ddavis-2015): templating GetNextTableIndexWidth<N> makes this method
// more than 2x faster, but with a large code size increase
template <typename T>
void DecodeStateLut::DecompressToBufferWidthAny(T* buffer) {
  ScopedMicroProfiler scoped_profiler(__func__, micro_profiler_);

  if (use_alternate_axis_) {
    const size_t stride = value_table_channel_stride_;
    size_t current_offset = 0;
    size_t count = count_indices_;

    while (count > 0) {
      const T* value_table = static_cast<const T*>(value_table_);
      for (size_t channel = 0; channel < num_channels_; channel++) {
        size_t index;
        switch (compressed_bit_width_) {
          case 1:
            index = GetNextTableIndexWidth1(current_offset);
            break;
          case 2:
            index = GetNextTableIndexWidth2(current_offset);
            break;
          case 3:
            index = GetNextTableIndexWidth3(current_offset);
            break;
          case 4:
            index = GetNextTableIndexWidth4(current_offset);
            break;
          case 5:
            index = GetNextTableIndexWidth5(current_offset);
            break;
          case 6:
            index = GetNextTableIndexWidth6(current_offset);
            break;
          case 7:
            index = GetNextTableIndexWidth7(current_offset);
            break;
          default:
            // Added to suppress -Wmaybe-uninitialized. Should never be reached.
            index = 0;
            break;
        }
        current_offset++;
        *buffer++ = value_table[index];
        value_table += stride;
      }
      count -= num_channels_;
    }
  } else {
    const size_t stride = value_table_channel_stride_;
    const T* value_table = static_cast<const T*>(value_table_);
    const size_t max_count = elements_per_channel_;
    size_t current_offset = 0;

    for (size_t channel = 0; channel < num_channels_; channel++) {
      size_t count = max_count;

      while (count-- > 0) {
        size_t index;
        switch (compressed_bit_width_) {
          case 1:
            index = GetNextTableIndexWidth1(current_offset);
            break;
          case 2:
            index = GetNextTableIndexWidth2(current_offset);
            break;
          case 3:
            index = GetNextTableIndexWidth3(current_offset);
            break;
          case 4:
            index = GetNextTableIndexWidth4(current_offset);
            break;
          case 5:
            index = GetNextTableIndexWidth5(current_offset);
            break;
          case 6:
            index = GetNextTableIndexWidth6(current_offset);
            break;
          case 7:
            index = GetNextTableIndexWidth7(current_offset);
            break;
          default:
            // Added to suppress -Wmaybe-uninitialized. Should never be reached.
            index = 0;
            break;
        }
        current_offset++;
        *buffer++ = value_table[index];
      }
      value_table += stride;
    }
  }
}

template void DecodeStateLut::DecompressToBufferWidthAny(bool*);
template void DecodeStateLut::DecompressToBufferWidthAny(float*);
template void DecodeStateLut::DecompressToBufferWidthAny(int8_t*);
template void DecodeStateLut::DecompressToBufferWidthAny(int16_t*);
template void DecodeStateLut::DecompressToBufferWidthAny(int32_t*);
template void DecodeStateLut::DecompressToBufferWidthAny(int64_t*);

inline size_t DecodeStateLut::GetNextTableIndexWidth7(
    const size_t current_offset) {
  const size_t current_byte_index = (current_offset >> 3) * 7;
  const uint8_t* indices = &compressed_indices_[current_byte_index];
  switch (current_offset & 0b111) {
    case 0:
      return indices[0] >> 1;
    case 1:
      return ((indices[0] & 0b1) << 6) | (indices[1] >> 2);
    case 2:
      return ((indices[1] & 0b11) << 5) | (indices[2] >> 3);
    case 3:
      return ((indices[2] & 0b111) << 4) | (indices[3] >> 4);
    case 4:
      return ((indices[3] & 0x0F) << 3) | (indices[4] >> 5);
    case 5:
      return ((indices[4] & 0x1F) << 2) | (indices[5] >> 6);
    case 6:
      return ((indices[5] & 0x3F) << 1) | (indices[6] >> 7);
    case 7:
      return indices[6] & 0x7F;
  }
  // NOTREACHED
  return 0;
}

inline size_t DecodeStateLut::GetNextTableIndexWidth6(
    const size_t current_offset) {
  const size_t current_byte_index = (current_offset >> 2) * 3;
  const uint8_t* indices = &compressed_indices_[current_byte_index];
  switch (current_offset & 0b11) {
    case 0:
      return indices[0] >> 2;
    case 1:
      return ((indices[0] & 0b11) << 4) | (indices[1] >> 4);
    case 2:
      return ((indices[1] & 0x0F) << 2) | (indices[2] >> 6);
    case 3:
      return indices[2] & 0x3F;
  }
  // NOTREACHED
  return 0;
}

inline size_t DecodeStateLut::GetNextTableIndexWidth5(
    const size_t current_offset) {
  const size_t current_byte_index = (current_offset >> 3) * 5;
  const uint8_t* indices = &compressed_indices_[current_byte_index];
  switch (current_offset & 0b111) {
    case 0:
      return indices[0] >> 3;
    case 1:
      return ((indices[0] & 0b111) << 2) | (indices[1] >> 6);
    case 2:
      return (indices[1] >> 1) & 0x1F;
    case 3:
      return ((indices[1] & 0b1) << 4) | (indices[2] >> 4);
    case 4:
      return ((indices[2] & 0x0F) << 1) | (indices[3] >> 7);
    case 5:
      return (indices[3] >> 2) & 0x1F;
    case 6:
      return ((indices[3] & 0b11) << 3) | (indices[4] >> 5);
    case 7:
      return indices[4] & 0x1F;
  }
  // NOTREACHED
  return 0;
}

inline size_t DecodeStateLut::GetNextTableIndexWidth4(
    const size_t current_offset) {
  if (current_offset & 1) {
    return compressed_indices_[current_offset >> 1] & 0x0F;
  } else {
    return compressed_indices_[current_offset >> 1] >> 4;
  }
}

inline size_t DecodeStateLut::GetNextTableIndexWidth3(
    const size_t current_offset) {
  const size_t current_byte_index = (current_offset >> 3) * 3;
  const uint8_t* indices = &compressed_indices_[current_byte_index];
  switch (current_offset & 0b111) {
    case 0:
      return indices[0] >> 5;
    case 1:
      return (indices[0] >> 2) & 0b111;
    case 2:
      return ((indices[0] & 0b11) << 1) | (indices[1] >> 7);
    case 3:
      return (indices[1] >> 4) & 0b111;
    case 4:
      return (indices[1] >> 1) & 0b111;
    case 5:
      return ((indices[1] & 0b1) << 2) | (indices[2] >> 6);
    case 6:
      return (indices[2] >> 3) & 0b111;
    case 7:
      return indices[2] & 0b111;
  }
  // NOTREACHED
  return 0;
}

inline size_t DecodeStateLut::GetNextTableIndexWidth2(
    const size_t current_offset) {
  if (current_offset & 0b10) {
    if (current_offset & 1) {
      return compressed_indices_[current_offset >> 2] & 0x03;
    } else {
      return (compressed_indices_[current_offset >> 2] >> 2) & 0x03;
    }
  } else {
    if (current_offset & 1) {
      return (compressed_indices_[current_offset >> 2] >> 4) & 0x03;
    } else {
      return (compressed_indices_[current_offset >> 2] >> 6) & 0x03;
    }
  }
}

inline size_t DecodeStateLut::GetNextTableIndexWidth1(
    const size_t current_offset) {
  const size_t shift = ~current_offset & 0b111;
  return (compressed_indices_[current_offset >> 3] >> shift) & 0b1;
}

}  // namespace micro
}  // namespace anet_runtime
