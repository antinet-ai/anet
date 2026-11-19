#include "built_model.h"

#include <cstring>

#include <sanitizer/asan_interface.h>

#include "anet_micro.h"

namespace anet_micro_fuzz {
namespace {

constexpr size_t kArenaBytes = 512 * 1024;
constexpr size_t kLargestModelBytes = 1024 * 1024;
constexpr size_t kLargestInputBytes = 64 * 1024;
// Larger than the furthest a lookup table index or a Huffman table offset reaches past a table
// the fuzzer makes, so such a read lands in a red zone rather than in the next constant.
constexpr size_t kRedZoneBytes = 2048;

// Every input starts from these same contents, so a finding never depends on what an earlier
// input left behind and always reproduces alone (specs/0070, HRD-10).
constexpr uint8_t kResetPattern = 0xA5;

alignas(16) uint8_t arena[kArenaBytes];
alignas(16) uint8_t model_bytes[kLargestModelBytes];
uint8_t input_bytes[kLargestInputBytes];
size_t previous_model_size = kLargestModelBytes;

flatbuffers::Offset<flatbuffers::Vector<uint8_t>> PlaceConstantBytes(
    flatbuffers::FlatBufferBuilder& builder, const std::vector<uint8_t>& bytes,
    ConstantPlacement placement) {
  if (placement == ConstantPlacement::kAlignedToSixteen) {
    builder.ForceVectorAlignment(bytes.size(), 1, 16);
    return builder.CreateVector(bytes);
  }
  // The builder writes back to front: the data ends up four bytes past an eight-byte boundary of
  // the finished model once the vector's own length is written in front of it.
  builder.PreAlign(bytes.size(), 8);
  builder.Pad(4);
  builder.StartVector(bytes.size(), 1, 1);
  builder.PushBytes(bytes.data(), bytes.size());
  return flatbuffers::Offset<flatbuffers::Vector<uint8_t>>(builder.EndVector(bytes.size()));
}

}  // namespace

uint8_t FuzzedFields::TakeByte() {
  if (offset_ >= size_) {
    ran_past_the_end_ = true;
    return 0;
  }
  return data_[offset_++];
}

uint16_t FuzzedFields::TakeUint16() {
  const uint16_t low = TakeByte();
  const uint16_t high = TakeByte();
  return static_cast<uint16_t>(low | (high << 8));
}

uint32_t FuzzedFields::TakeUint32() {
  const uint32_t low = TakeUint16();
  const uint32_t high = TakeUint16();
  return low | (high << 16);
}

float FuzzedFields::TakeFloat() {
  const uint32_t bits = TakeUint32();
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

std::vector<uint8_t> FuzzedFields::TakeBytes(size_t count) {
  if (count > size_ - offset_) {
    ran_past_the_end_ = true;
    offset_ = size_;
    return std::vector<uint8_t>(count, 0);
  }
  std::vector<uint8_t> bytes(data_ + offset_, data_ + offset_ + count);
  offset_ += count;
  return bytes;
}

BuiltModel BuildOneCustomOperatorModel(const std::vector<TensorSpec>& tensors,
                                       const CustomOperatorSpec& custom_operator) {
  // Where each constant's data and the red zone after it end, counted from the end of the
  // buffer, since the builder writes back to front and the final size is known only at the end.
  struct ConstantPosition {
    size_t data_start_from_end;
    size_t data_bytes;
    size_t red_zone_end_from_end;
  };
  std::vector<ConstantPosition> constant_positions;
  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<anet_runtime::Buffer>> buffers = {
      anet_runtime::CreateBuffer(builder)};
  std::vector<flatbuffers::Offset<anet_runtime::Tensor>> tensor_offsets;
  std::vector<int32_t> subgraph_inputs;
  for (const TensorSpec& tensor : tensors) {
    uint32_t buffer_index = 0;
    if (tensor.is_constant) {
      const size_t red_zone_end_from_end = builder.GetSize();
      builder.Pad(kRedZoneBytes);
      const auto data = PlaceConstantBytes(builder, tensor.constant_bytes, tensor.placement);
      // The vector's offset points at its 4-byte length, which comes just before the data.
      constant_positions.push_back({data.o - sizeof(flatbuffers::uoffset_t),
                                    tensor.constant_bytes.size(), red_zone_end_from_end});
      buffer_index = static_cast<uint32_t>(buffers.size());
      buffers.push_back(anet_runtime::CreateBuffer(builder, data));
    }
    flatbuffers::Offset<anet_runtime::QuantizationParameters> quantization = 0;
    if (!tensor.scales.empty()) {
      quantization = anet_runtime::CreateQuantizationParameters(
          builder, 0, 0, builder.CreateVector(tensor.scales),
          builder.CreateVector(tensor.zero_points), anet_runtime::QuantizationDetails_NONE, 0,
          tensor.quantized_dimension);
    }
    tensor_offsets.push_back(anet_runtime::CreateTensorDirect(
        builder, &tensor.shape, tensor.type, buffer_index, "tensor", quantization));
  }
  for (const int32_t input : custom_operator.inputs) {
    if (!tensors[static_cast<size_t>(input)].is_constant) {
      subgraph_inputs.push_back(input);
    }
  }
  const std::vector<flatbuffers::Offset<anet_runtime::Operator>> operators = {
      anet_runtime::CreateOperatorDirect(
          builder, 0, &custom_operator.inputs, &custom_operator.outputs,
          anet_runtime::BuiltinOptions_NONE, 0,
          custom_operator.custom_options.empty() ? nullptr : &custom_operator.custom_options)};
  const std::vector<flatbuffers::Offset<anet_runtime::SubGraph>> subgraphs = {
      anet_runtime::CreateSubGraphDirect(builder, &tensor_offsets, &subgraph_inputs,
                                         &custom_operator.outputs, &operators, "main")};
  const std::vector<flatbuffers::Offset<anet_runtime::OperatorCode>> operator_codes = {
      anet_runtime::CreateOperatorCode(builder, anet_runtime::BuiltinOperator_CUSTOM,
                                       builder.CreateString(custom_operator.custom_code), 1,
                                       anet_runtime::BuiltinOperator_CUSTOM)};
  const auto model =
      anet_runtime::CreateModelDirect(builder, 3, &operator_codes, &subgraphs, "fuzz", &buffers);
  anet_runtime::FinishModelBuffer(builder, model);
  BuiltModel built;
  const size_t final_size = builder.GetSize();
  built.bytes.assign(builder.GetBufferPointer(), builder.GetBufferPointer() + final_size);
  for (const ConstantPosition& position : constant_positions) {
    const size_t data_end = final_size - position.data_start_from_end + position.data_bytes;
    built.red_zones.push_back({data_end, final_size - position.red_zone_end_from_end});
  }
  return built;
}

void LoadWriteInvokeUnload(const BuiltModel& built, const uint8_t* input_source,
                           size_t input_source_size) {
  const size_t model_size = built.bytes.size();
  if (model_size > kLargestModelBytes) {
    return;
  }
  ASAN_UNPOISON_MEMORY_REGION(model_bytes, sizeof(model_bytes));
  std::memset(arena, kResetPattern, sizeof(arena));
  std::memset(input_bytes, kResetPattern, sizeof(input_bytes));
  if (previous_model_size > model_size) {
    std::memset(model_bytes + model_size, kResetPattern, previous_model_size - model_size);
  }
  previous_model_size = model_size;
  // The runtime reads the model in place, so it is copied to an aligned buffer first, exactly
  // as firmware keeps a model in aligned flash.
  std::memcpy(model_bytes, built.bytes.data(), model_size);
  ASAN_POISON_MEMORY_REGION(model_bytes + model_size, sizeof(model_bytes) - model_size);
  anet_micro_model* loaded = nullptr;
  if (anet_micro_load(model_bytes, model_size, arena, kArenaBytes, &loaded, nullptr) !=
      ANET_MICRO_OK) {
    return;
  }
  // Only now: a successful load ends by hashing every byte of the model, red zones included.
  for (const ByteRange& red_zone : built.red_zones) {
    ASAN_POISON_MEMORY_REGION(model_bytes + red_zone.start, red_zone.end - red_zone.start);
  }
  size_t input_count = 0;
  if (anet_micro_input_count(loaded, &input_count) != ANET_MICRO_OK) {
    __builtin_trap();
  }
  for (size_t index = 0; index < input_count; ++index) {
    anet_micro_tensor_info info;
    if (anet_micro_input_info(loaded, index, &info) != ANET_MICRO_OK ||
        info.byte_size > kLargestInputBytes) {
      continue;
    }
    if (input_source_size > 0) {
      for (size_t byte = 0; byte < info.byte_size; ++byte) {
        input_bytes[byte] = input_source[byte % input_source_size];
      }
    }
    // A type the API cannot name is refused here, which is the behaviour under test.
    const anet_micro_status written =
        anet_micro_write_input(loaded, index, info.type, input_bytes, info.byte_size);
    if (written != ANET_MICRO_OK && written != ANET_MICRO_ERROR_TENSOR_MISMATCH) {
      __builtin_trap();
    }
  }
  anet_micro_digest digest;
  const anet_micro_status invoked = anet_micro_invoke(loaded, &digest);
  if (invoked != ANET_MICRO_OK && invoked != ANET_MICRO_ERROR_INVOKE_FAILED) {
    __builtin_trap();
  }
  if (anet_micro_unload(loaded) != ANET_MICRO_OK) {
    __builtin_trap();
  }
}

}  // namespace anet_micro_fuzz
