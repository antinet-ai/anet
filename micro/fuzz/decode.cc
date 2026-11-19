// libFuzzer target for the Decode operator, which unpacks compressed constant tensors
// (specs/0076, FUP-2). The fuzz input is read front to back as:
//
//   1 byte     decode pairs in the operator, 1 + value % 2
//   per pair:
//     1 byte   decode type, value % 4: lookup table, Huffman, prune, or a raw type byte that
//              follows (custom and unknown types)
//     15 bytes the ancillary header after its type byte: version, reserved, type-specific bytes
//     1 byte   output type, value % 7 into kOutputTypes
//     1 byte   output rank, value % 5, then one byte per dimension, value % 9
//     1 byte   output quantization, value % 4: none, one scale, one scale per channel on the
//              first or on the last dimension; then one zero point per scale, as int8
//     1 byte   placement: bit 0 feeds the encoded tensor at run time instead of as a constant,
//              bit 1 starts the encoded data four bytes past an eight-byte boundary, bit 2 the
//              ancillary data
//     2 bytes  table byte count, value % 4096, then the table that follows the header
//     2 bytes  encoded byte count, value % 4096, then the encoded bytes
//   the rest   bytes for any run-time input
#include <cstddef>
#include <cstdint>
#include <vector>

#include "built_model.h"

namespace {

constexpr size_t kHeaderBytes = 16;
constexpr size_t kTableByteChoices = 4096;
constexpr size_t kEncodedByteChoices = 4096;
constexpr uint8_t kDimensionChoices = 9;
constexpr uint8_t kRankChoices = 5;

// The decode types the runtime knows (kernels/decode_state.h).
constexpr uint8_t kLookupTableType = 0;
constexpr uint8_t kHuffmanType = 1;
constexpr uint8_t kPruneType = 2;

constexpr anet_runtime::TensorType kOutputTypes[] = {
    anet_runtime::TensorType_BOOL,  anet_runtime::TensorType_FLOAT32,
    anet_runtime::TensorType_INT8,  anet_runtime::TensorType_INT16,
    anet_runtime::TensorType_INT32, anet_runtime::TensorType_INT64,
    anet_runtime::TensorType_UINT8,
};

enum class OutputQuantization { kNone, kOneScale, kPerChannelFirst, kPerChannelLast };

uint8_t DecodeTypeFrom(anet_micro_fuzz::FuzzedFields& fields) {
  const uint8_t selector = fields.TakeByte() % 4;
  switch (selector) {
    case 0:
      return kLookupTableType;
    case 1:
      return kHuffmanType;
    case 2:
      return kPruneType;
    default:
      return fields.TakeByte();
  }
}

anet_micro_fuzz::TensorSpec OutputFrom(anet_micro_fuzz::FuzzedFields& fields) {
  anet_micro_fuzz::TensorSpec output;
  output.type = kOutputTypes[fields.TakeByte() % (sizeof(kOutputTypes) / sizeof(kOutputTypes[0]))];
  output.is_constant = false;
  output.placement = anet_micro_fuzz::ConstantPlacement::kAlignedToSixteen;
  output.quantized_dimension = 0;
  const uint8_t rank = fields.TakeByte() % kRankChoices;
  for (uint8_t dimension = 0; dimension < rank; ++dimension) {
    output.shape.push_back(fields.TakeByte() % kDimensionChoices);
  }
  const auto quantization = static_cast<OutputQuantization>(fields.TakeByte() % 4);
  if (quantization == OutputQuantization::kNone) {
    return output;
  }
  size_t channels = 1;
  if (rank > 0 && quantization != OutputQuantization::kOneScale) {
    output.quantized_dimension = quantization == OutputQuantization::kPerChannelFirst ? 0 : rank - 1;
    const int32_t dimension = output.shape[static_cast<size_t>(output.quantized_dimension)];
    channels = dimension > 0 ? static_cast<size_t>(dimension) : 1;
  }
  for (size_t channel = 0; channel < channels; ++channel) {
    output.scales.push_back(1.0f);
    output.zero_points.push_back(static_cast<int8_t>(fields.TakeByte()));
  }
  return output;
}

anet_micro_fuzz::ConstantPlacement PlacementFrom(uint8_t flags, uint8_t bit) {
  return (flags & bit) != 0 ? anet_micro_fuzz::ConstantPlacement::kFourPastEight
                            : anet_micro_fuzz::ConstantPlacement::kAlignedToSixteen;
}

void AddDecodePair(anet_micro_fuzz::FuzzedFields& fields,
                   std::vector<anet_micro_fuzz::TensorSpec>& tensors,
                   anet_micro_fuzz::CustomOperatorSpec& decode) {
  std::vector<uint8_t> ancillary_bytes = {DecodeTypeFrom(fields)};
  const std::vector<uint8_t> header_rest = fields.TakeBytes(kHeaderBytes - 1);
  ancillary_bytes.insert(ancillary_bytes.end(), header_rest.begin(), header_rest.end());
  anet_micro_fuzz::TensorSpec output = OutputFrom(fields);
  const uint8_t placement_flags = fields.TakeByte();
  const std::vector<uint8_t> table = fields.TakeBytes(fields.TakeUint16() % kTableByteChoices);
  ancillary_bytes.insert(ancillary_bytes.end(), table.begin(), table.end());
  const std::vector<uint8_t> encoded_bytes =
      fields.TakeBytes(fields.TakeUint16() % kEncodedByteChoices);

  anet_micro_fuzz::TensorSpec encoded;
  encoded.shape = {static_cast<int32_t>(encoded_bytes.size())};
  encoded.type = anet_runtime::TensorType_UINT8;
  encoded.is_constant = (placement_flags & 1) == 0;
  encoded.constant_bytes = encoded_bytes;
  encoded.placement = PlacementFrom(placement_flags, 2);
  encoded.quantized_dimension = 0;

  anet_micro_fuzz::TensorSpec ancillary;
  ancillary.shape = {static_cast<int32_t>(ancillary_bytes.size())};
  ancillary.type = anet_runtime::TensorType_UINT8;
  ancillary.is_constant = true;
  ancillary.constant_bytes = ancillary_bytes;
  ancillary.placement = PlacementFrom(placement_flags, 4);
  ancillary.quantized_dimension = 0;

  const auto first_index = static_cast<int32_t>(tensors.size());
  tensors.push_back(encoded);
  tensors.push_back(ancillary);
  tensors.push_back(output);
  decode.inputs.push_back(first_index);
  decode.inputs.push_back(first_index + 1);
  decode.outputs.push_back(first_index + 2);
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  anet_micro_fuzz::FuzzedFields fields(data, size);
  std::vector<anet_micro_fuzz::TensorSpec> tensors;
  anet_micro_fuzz::CustomOperatorSpec decode;
  // The runtime registers Decode as a custom operator under this name (micro_mutable_op_resolver.h).
  decode.custom_code = "ANET_MICRO_RUNTIME_DECODE";
  const uint8_t pair_count = 1 + fields.TakeByte() % 2;
  for (uint8_t pair = 0; pair < pair_count; ++pair) {
    AddDecodePair(fields, tensors, decode);
  }
  if (fields.RanPastTheEnd()) {
    return -1;
  }
  const anet_micro_fuzz::BuiltModel model =
      anet_micro_fuzz::BuildOneCustomOperatorModel(tensors, decode);
  anet_micro_fuzz::LoadWriteInvokeUnload(model, fields.Rest(), fields.RestSize());
  return 0;
}
