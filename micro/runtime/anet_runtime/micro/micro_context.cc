#include "anet_runtime/micro/micro_context.h"

#include <algorithm>
#include <cstddef>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/decompress.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace micro {
namespace {

int GetTensorIndex(int index, int max_size, const int* tensor_indices) {
  if (index >= 0 && index < max_size) {
    const int tensor_index = tensor_indices[index];
    if (tensor_index != kAnetRuntimeOptionalTensor) {
      return tensor_index;
    }
  }
  return -1;
}

}  // namespace

AnetRuntimeTensor* MicroContext::AllocateTempInputTensor(const AnetRuntimeNode* node,
                                                    int index) {
  const int tensor_index =
      GetTensorIndex(index, node->inputs->size, node->inputs->data);
  if (tensor_index < 0) {
    return nullptr;
  }
  return AllocateTempAnetRuntimeTensor(tensor_index);
}

AnetRuntimeTensor* MicroContext::AllocateTempOutputTensor(const AnetRuntimeNode* node,
                                                     int index) {
  const int tensor_index =
      GetTensorIndex(index, node->outputs->size, node->outputs->data);
  if (tensor_index < 0) {
    return nullptr;
  }
  if (index < kLargestTrackedOutputCount) {
    prepared_outputs_ |= uint64_t{1} << index;
  }
  return AllocateTempAnetRuntimeTensor(tensor_index);
}

AnetRuntimeTensor* MicroContext::AllocateTempIntermediateTensor(
    const AnetRuntimeNode* node, int index) {
  const int tensor_index = GetTensorIndex(index, node->intermediates->size,
                                          node->intermediates->data);
  if (tensor_index < 0) {
    return nullptr;
  }
  return AllocateTempAnetRuntimeTensor(tensor_index);
}

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

void* MicroContext::DecompressTensorToBuffer(
    const AnetRuntimeEvalTensor& tensor,
    const CompressionTensorData& compression_data, void* buffer) {
  ANET_RUNTIME_DCHECK(compression_data.scheme == CompressionScheme::kBinQuant);
  ANET_RUNTIME_DCHECK(buffer != nullptr);
  size_t count = ElementCount(*tensor.dims);
  size_t num_channels = 1;

  if (compression_data.data.lut_data->is_per_channel_quantized) {
    const size_t channel_axis =
        compression_data.data.lut_data->use_alternate_axis
            ? tensor.dims->size - 1
            : 0;
    num_channels = tensor.dims->data[channel_axis];
  }

  DecompressionState ds(static_cast<uint8_t*>(tensor.data.data), count,
                        compression_data, num_channels, GetAlternateProfiler());

  switch (tensor.type) {
    case kAnetRuntimeBool: {
      return ds.DecompressToBuffer<bool>(buffer);
    } break;
    case kAnetRuntimeInt8: {
      return ds.DecompressToBuffer<int8_t>(buffer);
    } break;
    case kAnetRuntimeInt16: {
      return ds.DecompressToBuffer<int16_t>(buffer);
    } break;
    case kAnetRuntimeInt32: {
      return ds.DecompressToBuffer<int32_t>(buffer);
    } break;
    case kAnetRuntimeInt64: {
      return ds.DecompressToBuffer<int64_t>(buffer);
    } break;
    case kAnetRuntimeFloat32: {
      return ds.DecompressToBuffer<float>(buffer);
    } break;
    default: {
      MicroPrintf("Unsupported decompression tensor type %d", tensor.type);
    } break;
  }

  return nullptr;
}

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

AnetRuntimeStatus MicroContext::SetDecompressionMemory(
    const AlternateMemoryRegion* regions, size_t count) {
  if (decompress_regions_ != nullptr) {
    return kAnetRuntimeError;
  }

  decompress_regions_ = regions;
  decompress_regions_size_ = count;
  decompress_regions_allocations_ = static_cast<size_t*>(
      AllocatePersistentBuffer(sizeof(size_t) * decompress_regions_size_));
  if (decompress_regions_allocations_ == nullptr) {
    return kAnetRuntimeError;
  }
  ResetDecompressionMemoryAllocations();

  return kAnetRuntimeOk;
}

void* MicroContext::AllocateDecompressionMemory(size_t bytes,
                                                size_t alignment) {
  if (decompress_regions_ != nullptr) {
    for (size_t i = 0; i < decompress_regions_size_; i++) {
      const AlternateMemoryRegion* region = &decompress_regions_[i];
      uint8_t* start = static_cast<uint8_t*>(region->address) +
                       decompress_regions_allocations_[i];
      uint8_t* aligned_start = AlignPointerUp(start, alignment);
      size_t total = bytes + (aligned_start - start);
      if (total + decompress_regions_allocations_[i] <= region->bytes) {
        decompress_regions_allocations_[i] += total;
        return aligned_start;
      }
    }
  }

  return nullptr;
}

void MicroContext::ResetDecompressionMemoryAllocations() {
  if (decompress_regions_ == nullptr) {
    return;
  }
  ANET_RUNTIME_DCHECK(decompress_regions_allocations_ != nullptr);
  std::fill_n(decompress_regions_allocations_, decompress_regions_size_, 0);
}

AnetRuntimeStatus MicroContext::SetCustomDecodeRegistrations(
    const CustomDecodeRegistration* registrations, size_t count) {
  if (custom_decode_registrations_ != nullptr) {
    return kAnetRuntimeError;
  }
  custom_decode_registrations_ = registrations;
  custom_decode_registrations_size_ = count;
  return kAnetRuntimeOk;
}

void MicroContext::InitAnetRuntimeContext(AnetRuntimeContext* context) {
  context->impl_ = static_cast<void*>(this);
}

}  // namespace micro
}  // namespace anet_runtime
