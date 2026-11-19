// Shared by the structure-aware fuzz targets (specs/0076, FUP-2 and FUP-3): they carve the fuzz
// input into the fields one operator reads, build a valid one-operator model around them with the
// flatbuffer builder and run it through anet_micro_load, so the model check and every kernel
// check stay in the path.
#ifndef ANET_MICRO_FUZZ_BUILT_MODEL_H
#define ANET_MICRO_FUZZ_BUILT_MODEL_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "anet_runtime/micro/schema/schema_generated.h"

namespace anet_micro_fuzz {

// Hands out the fuzz input front to back, so a seed file is the fields written in order.
class FuzzedFields {
 public:
  FuzzedFields(const uint8_t* data, size_t size) : data_(data), size_(size) {}

  uint8_t TakeByte();
  uint16_t TakeUint16();
  uint32_t TakeUint32();
  float TakeFloat();
  std::vector<uint8_t> TakeBytes(size_t count);

  // A field asked for past the end reads as zero and marks the input as too short; the targets
  // skip such an input instead of running a model built from made-up fields.
  bool RanPastTheEnd() const { return ran_past_the_end_; }
  const uint8_t* Rest() const { return data_ + offset_; }
  size_t RestSize() const { return size_ - offset_; }

 private:
  const uint8_t* data_;
  size_t size_;
  size_t offset_ = 0;
  bool ran_past_the_end_ = false;
};

enum class ConstantPlacement {
  // Aligned to 16 bytes, as converters write every buffer.
  kAlignedToSixteen,
  // Four bytes past an eight-byte boundary, which the flatbuffer verifier accepts.
  kFourPastEight,
};

struct TensorSpec {
  std::vector<int32_t> shape;
  anet_runtime::TensorType type;
  bool is_constant;
  std::vector<uint8_t> constant_bytes;
  ConstantPlacement placement;
  // Empty for a tensor without quantization.
  std::vector<float> scales;
  std::vector<int64_t> zero_points;
  int32_t quantized_dimension;
};

struct CustomOperatorSpec {
  std::string custom_code;
  std::vector<uint8_t> custom_options;
  std::vector<int32_t> inputs;
  std::vector<int32_t> outputs;
};

struct ByteRange {
  size_t start;
  size_t end;
};

struct BuiltModel {
  std::vector<uint8_t> bytes;
  // Padding left after each constant's data. The model buffer is one object to
  // AddressSanitizer, so a read past a constant into the rest of the model is reported only
  // because these ranges are poisoned while the model runs.
  std::vector<ByteRange> red_zones;
};

// The model's inputs are the operator's non-constant inputs and its outputs are the operator's
// outputs, as a converter writes a one-operator model.
BuiltModel BuildOneCustomOperatorModel(const std::vector<TensorSpec>& tensors,
                                       const CustomOperatorSpec& custom_operator);

// Loads the model from a fresh aligned copy into a fresh arena, fills every input from
// input_source (repeated as needed), runs it once and unloads it. Any status other than the ones
// a hostile model may cause stops the process, so the fuzzer records it.
void LoadWriteInvokeUnload(const BuiltModel& model, const uint8_t* input_source,
                           size_t input_source_size);

}  // namespace anet_micro_fuzz

#endif
