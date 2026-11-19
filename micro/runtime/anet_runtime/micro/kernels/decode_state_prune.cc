#include "anet_runtime/micro/kernels/decode_state_prune.h"

#include <algorithm>
#include <cstddef>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_context.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_profiler.h"

namespace anet_runtime {
namespace micro {
AnetRuntimeStatus DecodeStatePrune::Setup(const AnetRuntimeTensor& input,
                                     const AnetRuntimeTensor& ancillary,
                                     const AnetRuntimeTensor& output) {
  const uint8_t* const ancillary_data = GetTensorData<uint8_t>(&ancillary);
  if (ancillary_data[kDcmVersionOffset] != 1) {
    MicroPrintf("unsupported version %u", ancillary_data[kDcmVersionOffset]);
    return kAnetRuntimeError;
  }

  // resolve num_channels_, use_alternate_axis_, and zero points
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

    ANET_RUNTIME_ENSURE_EQ(const_cast<AnetRuntimeContext*>(context_),
                           num_channels_,
                           static_cast<size_t>(quantization->zero_point->size));
    bool has_non_zero_zp =
        std::any_of(quantization->zero_point->data,
                    quantization->zero_point->data + num_channels_,
                    [](int zp) { return zp != 0; });

    if (output.type != kAnetRuntimeInt8) {
      // make sure all zero points are 0 (zero)
      ANET_RUNTIME_ENSURE_MSG(const_cast<AnetRuntimeContext*>(context_),
                         has_non_zero_zp == false,
                         "All zero-points must be zero");
    }

    if (num_channels_ > 1 && has_non_zero_zp) {
      // copy zero points
      MicroContext* micro_context = GetMicroContext(context_);
      const size_t bufsize = num_channels_ * sizeof(*zero_points_);
      zero_points_ = static_cast<decltype(zero_points_)>(
          micro_context->AllocatePersistentBuffer(bufsize));
      if (zero_points_ == nullptr) {
        MicroPrintf("unable to allocate zero_points_");
        return kAnetRuntimeError;
      }
      std::copy_n(quantization->zero_point->data, num_channels_, zero_points_);
    } else {
      single_zero_point_ = quantization->zero_point->data[0];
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

  // One mask bit per output element, and one table value per set bit, must fit
  // the tensors they sit in, because Decode reads them without a check
  // (specs/0076, FUP-4).
  size_t value_bytes = 0;
  ANET_RUNTIME_ENSURE_OK(context, ValueBytesOf(output.type, &value_bytes));
  ANET_RUNTIME_ENSURE(context, (count_indices_ + 7) / 8 <= input.bytes);
  size_t kept_values = 0;
  for (size_t element = 0; element < count_indices_; ++element) {
    kept_values += ReadBits(compressed_indices_, element, 1);
  }
  const uint64_t table_bytes = static_cast<uint64_t>(kept_values) * value_bytes;
  ANET_RUNTIME_ENSURE(context, table_bytes <= ancillary.bytes - kDcmSizeInBytes);
  ANET_RUNTIME_ENSURE(context, IsAlignedTo(value_table_, value_bytes));
  if (output.type == kAnetRuntimeBool) {
    ANET_RUNTIME_ENSURE(context,
                        BytesAreBools(static_cast<const uint8_t*>(value_table_),
                                      kept_values));
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus DecodeStatePrune::Decode(const AnetRuntimeEvalTensor& input,
                                      const AnetRuntimeEvalTensor& ancillary,
                                      const AnetRuntimeEvalTensor& output) {
  void* const buffer = const_cast<void*>(micro::GetTensorData<void>(&output));
  ANET_RUNTIME_DCHECK(buffer != nullptr);

  switch (output.type) {
    case kAnetRuntimeBool:
      DecompressToBuffer<int8_t>(buffer);
      break;
    case kAnetRuntimeFloat32:
      DecompressToBuffer<int32_t>(buffer);
      break;
    case kAnetRuntimeInt8:
      if (num_channels_ > 1 && zero_points_ != nullptr) {
        DecompressToBufferPerChannelInt8(buffer);
      } else {
        DecompressToBuffer<int8_t>(buffer);
      }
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
void DecodeStatePrune::DecompressToBuffer(void* vp) {
  ScopedMicroProfiler scoped_profiler(__func__, micro_profiler_);

  T* buffer = static_cast<T*>(vp);
  const T* value_table = static_cast<const T*>(value_table_);
  const size_t max_count = count_indices_;
  const uint8_t* const indices = compressed_indices_;

  for (size_t index = 0; index < max_count; index++) {
    size_t shift = ~index & 0b111;
    size_t is_not_zp = (indices[index >> 3] >> shift) & 0b1;

    if (is_not_zp) {
      *buffer++ = *value_table++;
    } else {
      *buffer++ = single_zero_point_;
    }
  }
}

void DecodeStatePrune::DecompressToBufferPerChannelInt8(void* vp) {
  ANET_RUNTIME_DCHECK(zero_points_ != nullptr);
  ScopedMicroProfiler scoped_profiler(__func__, micro_profiler_);

  int8_t* buffer = static_cast<int8_t*>(vp);
  size_t current_offset = 0;
  const uint8_t* const indices = compressed_indices_;
  const int8_t* value_table = static_cast<const int8_t*>(value_table_);

  if (use_alternate_axis_) {
    const size_t max_channels = num_channels_;
    size_t count = count_indices_;

    while (count > 0) {
      for (size_t channel = 0; channel < max_channels; channel++) {
        const int8_t zp = zero_points_[channel];
        size_t shift = ~current_offset & 0b111;
        size_t is_not_zp = (indices[current_offset >> 3] >> shift) & 0b1;

        if (is_not_zp) {
          *buffer++ = *value_table++;
        } else {
          *buffer++ = zp;
        }
        current_offset++;
      }
      count -= max_channels;
    }
  } else {
    const size_t max_count = elements_per_channel_;

    for (size_t channel = 0; channel < num_channels_; channel++) {
      size_t count = max_count;
      const int8_t zp = zero_points_[channel];

      while (count-- > 0) {
        size_t shift = ~current_offset & 0b111;
        size_t is_not_zp = (indices[current_offset >> 3] >> shift) & 0b1;

        if (is_not_zp) {
          *buffer++ = *value_table++;
        } else {
          *buffer++ = zp;
        }
        current_offset++;
      }
    }
  }
}

template void DecodeStatePrune::DecompressToBuffer<int8_t>(void*);
template void DecodeStatePrune::DecompressToBuffer<int16_t>(void*);
template void DecodeStatePrune::DecompressToBuffer<int32_t>(void*);
template void DecodeStatePrune::DecompressToBuffer<int64_t>(void*);

}  // namespace micro
}  // namespace anet_runtime
