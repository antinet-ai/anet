#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

#include "anet_runtime/micro/kernels/decompress.h"

#include <cstddef>
#include <type_traits>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
template <typename T>
T* DecompressionState::DecompressToBuffer(void* buffer) {
  ANET_RUNTIME_DCHECK(compressed_bit_width_ <= LookupTableData::kMaxBitWidth);
  ANET_RUNTIME_DCHECK(compressed_bit_width_ > 0);

  if constexpr (std::is_same_v<T, int8_t>) {
    if (!comp_data_.data.lut_data->use_alternate_axis) {
      if (comp_data_.data.lut_data->compressed_bit_width == 4) {
        DecompressToBufferWidth4_16(static_cast<int8_t*>(buffer));
        return static_cast<T*>(buffer);
      } else if (comp_data_.data.lut_data->compressed_bit_width == 3) {
        DecompressToBufferWidth3_32(static_cast<int8_t*>(buffer));
        return static_cast<T*>(buffer);
      } else if (comp_data_.data.lut_data->compressed_bit_width == 2) {
        DecompressToBufferWidth2_16(static_cast<int8_t*>(buffer));
        return static_cast<T*>(buffer);
      }
    }
  }
  DecompressToBufferWidthAny<T>(static_cast<T*>(buffer));

  return static_cast<T*>(buffer);
}

template bool* DecompressionState::DecompressToBuffer<bool>(void*);
template float* DecompressionState::DecompressToBuffer<float>(void*);
template int8_t* DecompressionState::DecompressToBuffer<int8_t>(void*);
template int16_t* DecompressionState::DecompressToBuffer<int16_t>(void*);
template int32_t* DecompressionState::DecompressToBuffer<int32_t>(void*);
template int64_t* DecompressionState::DecompressToBuffer<int64_t>(void*);

}  // namespace micro
}  // namespace anet_runtime

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
