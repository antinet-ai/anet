#ifndef ANET_RUNTIME_MICRO_COMPRESSION_H_
#define ANET_RUNTIME_MICRO_COMPRESSION_H_

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {

//
// Compressed tensors
//

static constexpr const char* kCompressionMetadataString =
    "COMPRESSION_METADATA";

enum class CompressionScheme : uint8_t {
  kBinQuant,
};

struct LookupTableData {
  static constexpr size_t kMaxBitWidth = 7;
  static constexpr size_t kMaxValueTableChannelStride = 128;

  const void* value_table;             // Pointer into FlatBuffer Values.
  uint8_t value_table_channel_stride;  // elements per channel
  uint8_t compressed_bit_width : 3;    // 1 to 7 bits
  bool is_per_channel_quantized : 1;   // tensor is per-channel quantized
  bool use_alternate_axis : 1;         // shape default channel:
                                       // 0 = first, 1 = last
  uint8_t reserved : 3;
};

union CompressionData {
  LookupTableData* lut_data;
};

struct CompressionTensorData {
  CompressionScheme scheme;
  CompressionData data;
};

struct CompressedTensorList {
  // Sparsely populated array with the same number of elements as there are
  // tensors in the Subgraph. An alternative would include a tensor index in
  // the struct for each and walk the list on look up. This could be slow.
  const CompressionTensorData** tensors;
};

}  // namespace micro

using micro::CompressedTensorList;
using micro::CompressionData;
using micro::CompressionScheme;
using micro::CompressionTensorData;
using micro::kCompressionMetadataString;
using micro::LookupTableData;

}  // namespace anet_runtime

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
#endif  // ANET_RUNTIME_MICRO_COMPRESSION_H_
