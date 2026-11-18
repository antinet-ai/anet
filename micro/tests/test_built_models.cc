// Models built in the test with the flatbuffer builder, which needs a heap, so these tests run
// on the host only; the device runs every other test.
#include <cstring>
#include <limits>
#include <vector>

#include "check.h"
#include "fixtures.h"
#include "anet_runtime/micro/schema/schema_generated.h"
#include "flatbuffers/flexbuffers.h"
#include "test_list.h"

namespace anet_micro_test {
namespace {

enum class Damage {
  kNone,
  kMissingCustomOperator,
  kOperatorInputOutOfRange,
  kBufferOutsideTheFile,
  kOperatorWithoutInputs,
  kRankAboveSix,
  kConstantDataShort,
  kScaleNotANumber,
  kScaleInfinite,
  kScaleZero,
  kScaleNegative,
  kZeroPointOutsideItsType,
  kCustomOptionsNotAFlexBuffer,
  kCustomOptionsValid,
};

constexpr size_t kParameterCount = 4;
const float kParameters[kParameterCount] = {1.5f, 2.5f, 3.5f, 4.5f};

alignas(16) uint8_t built_model[4096];

// A one-operator gather model: output = parameters[index], with a four-element float table.
float IndexScaleFor(Damage damage) {
  switch (damage) {
    case Damage::kScaleNotANumber:
      return std::numeric_limits<float>::quiet_NaN();
    case Damage::kScaleInfinite:
      return std::numeric_limits<float>::infinity();
    case Damage::kScaleZero:
      return 0.0f;
    case Damage::kScaleNegative:
      return -0.5f;
    default:
      return 1.0f;
  }
}

std::vector<uint8_t> CustomOptionsFor(Damage damage) {
  if (damage == Damage::kCustomOptionsNotAFlexBuffer) {
    return {0xFF, 0x00, 0x7F, 0x13, 0x08};
  }
  if (damage == Damage::kCustomOptionsValid) {
    flexbuffers::Builder options;
    options.Map([&]() { options.Int("threshold", 3); });
    options.Finish();
    return options.GetBuffer();
  }
  return {};
}

size_t BuildGatherModel(Damage damage) {
  flatbuffers::FlatBufferBuilder builder;
  const size_t parameter_byte_count =
      damage == Damage::kConstantDataShort ? sizeof(kParameters) - sizeof(float) : sizeof(kParameters);
  const auto parameter_bytes = builder.CreateVector(
      reinterpret_cast<const uint8_t*>(kParameters), parameter_byte_count);
  const uint64_t outside_offset = damage == Damage::kBufferOutsideTheFile ? 1u << 20 : 0;
  const uint64_t outside_size = damage == Damage::kBufferOutsideTheFile ? 16 : 0;
  const std::vector<flatbuffers::Offset<anet_runtime::Buffer>> buffers = {
      anet_runtime::CreateBuffer(builder),
      anet_runtime::CreateBuffer(builder, parameter_bytes),
      anet_runtime::CreateBuffer(builder, 0, outside_offset, outside_size),
  };

  const std::vector<int32_t> table_shape =
      damage == Damage::kRankAboveSix
          ? std::vector<int32_t>{1, 1, 1, 1, 1, 1, static_cast<int32_t>(kParameterCount)}
          : std::vector<int32_t>{static_cast<int32_t>(kParameterCount)};
  const std::vector<int32_t> one_shape = {1};
  const std::vector<float> index_scales = {IndexScaleFor(damage)};
  const std::vector<int64_t> index_zero_points = {
      damage == Damage::kZeroPointOutsideItsType ? int64_t{1} << 40 : 0};
  const auto index_quantization = anet_runtime::CreateQuantizationParametersDirect(
      builder, nullptr, nullptr, &index_scales, &index_zero_points);
  const std::vector<flatbuffers::Offset<anet_runtime::Tensor>> tensors = {
      anet_runtime::CreateTensorDirect(builder, &table_shape, anet_runtime::TensorType_FLOAT32, 1, "table"),
      anet_runtime::CreateTensorDirect(builder, &one_shape, anet_runtime::TensorType_INT32, 0, "index",
                                       index_quantization),
      anet_runtime::CreateTensorDirect(builder, &one_shape, anet_runtime::TensorType_FLOAT32, 2, "value"),
  };

  const int32_t first_input = damage == Damage::kOperatorInputOutOfRange ? 9 : 0;
  const std::vector<int32_t> operator_inputs = {first_input, 1};
  const std::vector<int32_t> operator_outputs = {2};
  const auto gather_options = anet_runtime::CreateGatherOptions(builder, 0, 0).Union();
  const std::vector<uint8_t> custom_options = CustomOptionsFor(damage);
  const std::vector<flatbuffers::Offset<anet_runtime::Operator>> operators = {
      anet_runtime::CreateOperatorDirect(
          builder, 0, damage == Damage::kOperatorWithoutInputs ? nullptr : &operator_inputs,
          &operator_outputs, anet_runtime::BuiltinOptions_GatherOptions, gather_options,
          custom_options.empty() ? nullptr : &custom_options)};

  const std::vector<int32_t> subgraph_inputs = {1};
  const std::vector<int32_t> subgraph_outputs = {2};
  const std::vector<flatbuffers::Offset<anet_runtime::SubGraph>> subgraphs = {
      anet_runtime::CreateSubGraphDirect(builder, &tensors, &subgraph_inputs, &subgraph_outputs,
                                   &operators, "main")};

  const bool custom = damage == Damage::kMissingCustomOperator ||
                      damage == Damage::kCustomOptionsNotAFlexBuffer ||
                      damage == Damage::kCustomOptionsValid;
  const std::vector<flatbuffers::Offset<anet_runtime::OperatorCode>> operator_codes = {
      anet_runtime::CreateOperatorCode(
          builder, custom ? anet_runtime::BuiltinOperator_CUSTOM : anet_runtime::BuiltinOperator_GATHER,
          custom ? builder.CreateString("AnetNotAnOperator") : 0, 1,
          custom ? anet_runtime::BuiltinOperator_CUSTOM : anet_runtime::BuiltinOperator_GATHER)};

  const auto model = anet_runtime::CreateModelDirect(builder, 3, &operator_codes, &subgraphs, "test",
                                               &buffers);
  anet_runtime::FinishModelBuffer(builder, model);
  if (builder.GetSize() > sizeof(built_model)) {
    return 0;
  }
  std::memcpy(built_model, builder.GetBufferPointer(), builder.GetSize());
  return builder.GetSize();
}

}  // namespace

void AMissingCustomOperatorIsNamed() {
  const size_t size = BuildGatherModel(Damage::kMissingCustomOperator);
  ANET_CHECK(size > 0);
  anet_micro_model* model = nullptr;
  anet_micro_failure failure;
  ANET_CHECK(LoadModel(built_model, size, &model, &failure) ==
             ANET_MICRO_ERROR_OPERATOR_UNAVAILABLE);
  ANET_CHECK(failure.operator_code == anet_runtime::BuiltinOperator_CUSTOM);
  ANET_CHECK(std::strcmp(failure.operator_name, "AnetNotAnOperator") == 0);
}

void AnOperatorTensorIndexOutOfRangeIsRefused() {
  const size_t size = BuildGatherModel(Damage::kOperatorInputOutOfRange);
  ANET_CHECK(size > 0);
  anet_micro_model* model = nullptr;
  ANET_CHECK(LoadModel(built_model, size, &model, nullptr) == ANET_MICRO_ERROR_MODEL_INVALID);
}

void ABufferOutsideTheFileIsRefused() {
  const size_t size = BuildGatherModel(Damage::kBufferOutsideTheFile);
  ANET_CHECK(size > 0);
  anet_micro_model* model = nullptr;
  ANET_CHECK(LoadModel(built_model, size, &model, nullptr) == ANET_MICRO_ERROR_MODEL_INVALID);
}

void EachContentRuleRefusesItsFault() {
  const Damage refused[] = {Damage::kOperatorWithoutInputs,  Damage::kRankAboveSix,
                            Damage::kConstantDataShort,     Damage::kScaleNotANumber,
                            Damage::kScaleInfinite,         Damage::kScaleZero,
                            Damage::kScaleNegative,         Damage::kZeroPointOutsideItsType,
                            Damage::kCustomOptionsNotAFlexBuffer};
  for (const Damage damage : refused) {
    const size_t size = BuildGatherModel(damage);
    ANET_CHECK(size > 0);
    anet_micro_model* model = nullptr;
    ANET_CHECK(LoadModel(built_model, size, &model, nullptr) == ANET_MICRO_ERROR_MODEL_INVALID);
  }
}

void ValidCustomOptionsPassTheContentRules() {
  // The operator is still missing, so passing the content rules shows as the operator check's
  // refusal instead of an invalid model.
  const size_t size = BuildGatherModel(Damage::kCustomOptionsValid);
  ANET_CHECK(size > 0);
  anet_micro_model* model = nullptr;
  ANET_CHECK(LoadModel(built_model, size, &model, nullptr) == ANET_MICRO_ERROR_OPERATOR_UNAVAILABLE);
}

void AKernelFailureIsReportedAsInvokeFailed() {
  const size_t size = BuildGatherModel(Damage::kNone);
  ANET_CHECK(size > 0);
  anet_micro_model* model = nullptr;
  ANET_CHECK(LoadModel(built_model, size, &model, nullptr) == ANET_MICRO_OK);

  anet_micro_digest digest;
  int32_t index = 2;
  ANET_CHECK(anet_micro_write_input(model, 0, ANET_MICRO_TYPE_INT32, &index, sizeof(index)) ==
             ANET_MICRO_OK);
  ANET_CHECK(anet_micro_invoke(model, &digest) == ANET_MICRO_OK);
  float value = 0.0f;
  ANET_CHECK(anet_micro_read_output(model, 0, ANET_MICRO_TYPE_FLOAT32, &value, sizeof(value)) ==
             ANET_MICRO_OK);
  ANET_CHECK(value == kParameters[2]);

  index = 99;
  ANET_CHECK(anet_micro_write_input(model, 0, ANET_MICRO_TYPE_INT32, &index, sizeof(index)) ==
             ANET_MICRO_OK);
  anet_micro_digest untouched = {};
  ANET_CHECK(anet_micro_invoke(model, &untouched) == ANET_MICRO_ERROR_INVOKE_FAILED);
  const anet_micro_digest zero_digest = {};
  ANET_CHECK(BytesEqual(untouched.bytes, zero_digest.bytes, ANET_MICRO_DIGEST_BYTES));
  ANET_CHECK(anet_micro_unload(model) == ANET_MICRO_OK);
}

}  // namespace anet_micro_test
