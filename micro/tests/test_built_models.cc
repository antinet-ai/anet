// Models built in the test with the flatbuffer builder, which needs a heap, so these tests run
// on the host only; the device runs every other test.
#include <cstring>
#include <limits>
#include <vector>

#include "check.h"
#include "fixtures.h"
#include "model_check.h"
#include "anet_runtime/micro/micro_mutable_op_resolver.h"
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
  kOperatorWithoutOutputs,
  kRankAboveSix,
  kConstantDataShort,
  kScaleNotANumber,
  kScaleInfinite,
  kScaleZero,
  kScaleNegative,
  kZeroPointOutsideItsType,
  kCustomOptionsNotAFlexBuffer,
  kCustomOptionsRootMisaligned,
  kCustomOptionsValid,
  kZeroPointMisaligned,
  kConstantDataMisaligned,
  kBoolConstantNotZeroOrOne,
  kSubgraphWithoutTensors,
  kOutputHoldsConstantData,
  kInputHoldsConstantData,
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
  if (damage == Damage::kCustomOptionsRootMisaligned) {
    // An 8-byte unsigned integer at offset 0, one byte of padding, then the 8-byte root
    // reference at offset 9 pointing back 9 bytes to it: the target is aligned, which the
    // verifier checks, and the root is not, which it does not.
    constexpr uint8_t kIndirectUintOfWidthEight = (7 << 2) | 3;
    return {5, 0, 0, 0, 0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0, kIndirectUintOfWidthEight, 8};
  }
  if (damage == Damage::kCustomOptionsValid) {
    flexbuffers::Builder options;
    options.Map([&]() { options.Int("threshold", 3); });
    options.Finish();
    return options.GetBuffer();
  }
  return {};
}

constexpr int64_t kEightByteValue = 1;

// Starts the next vector's data 4 bytes past an 8-byte boundary of the finished
// model, which the flatbuffer verifier accepts because it aligns vectors only
// to their 4-byte length.
void StartEightBytesMisaligned(flatbuffers::FlatBufferBuilder &builder,
                               size_t element_count, size_t element_size) {
  builder.PreAlign(sizeof(int64_t), alignof(int64_t));
  builder.Pad(4);
  builder.StartVector(element_count, element_size, 1);
  builder.PushBytes(reinterpret_cast<const uint8_t *>(&kEightByteValue),
                    sizeof(kEightByteValue));
}

flatbuffers::Offset<flatbuffers::Vector<uint8_t>>
ExtraConstantBytes(flatbuffers::FlatBufferBuilder &builder, Damage damage) {
  if (damage == Damage::kConstantDataMisaligned) {
    StartEightBytesMisaligned(builder, sizeof(kEightByteValue), 1);
    return flatbuffers::Offset<flatbuffers::Vector<uint8_t>>(
        builder.EndVector(sizeof(kEightByteValue)));
  }
  const uint8_t not_a_bool = 2;
  return builder.CreateVector(&not_a_bool, 1);
}

flatbuffers::Offset<flatbuffers::Vector<int64_t>>
IndexZeroPoints(flatbuffers::FlatBufferBuilder &builder, Damage damage) {
  if (damage == Damage::kZeroPointMisaligned) {
    StartEightBytesMisaligned(builder, 1, sizeof(int64_t));
    return flatbuffers::Offset<flatbuffers::Vector<int64_t>>(
        builder.EndVector(1));
  }
  const std::vector<int64_t> zero_points = {
      damage == Damage::kZeroPointOutsideItsType ? int64_t{1} << 40 : 0};
  return builder.CreateVector(zero_points);
}

bool AddsExtraConstant(Damage damage) {
  return damage == Damage::kConstantDataMisaligned ||
         damage == Damage::kBoolConstantNotZeroOrOne;
}

size_t BuildGatherModel(Damage damage) {
  flatbuffers::FlatBufferBuilder builder;
  const size_t parameter_byte_count =
      damage == Damage::kConstantDataShort ? sizeof(kParameters) - sizeof(float) : sizeof(kParameters);
  const auto parameter_bytes = builder.CreateVector(
      reinterpret_cast<const uint8_t*>(kParameters), parameter_byte_count);
  const uint64_t outside_offset = damage == Damage::kBufferOutsideTheFile ? 1u << 20 : 0;
  const uint64_t outside_size = damage == Damage::kBufferOutsideTheFile ? 16 : 0;
  std::vector<flatbuffers::Offset<anet_runtime::Buffer>> buffers = {
      anet_runtime::CreateBuffer(builder),
      anet_runtime::CreateBuffer(builder, parameter_bytes),
      anet_runtime::CreateBuffer(builder, 0, outside_offset, outside_size),
  };
  if (AddsExtraConstant(damage)) {
    buffers.push_back(anet_runtime::CreateBuffer(
        builder, ExtraConstantBytes(builder, damage)));
  }
  // One correctly sized and aligned four-byte value, so only its role makes the model invalid.
  const bool writes_into_a_constant = damage == Damage::kOutputHoldsConstantData ||
                                      damage == Damage::kInputHoldsConstantData;
  const uint32_t written_constant_buffer = static_cast<uint32_t>(buffers.size());
  if (writes_into_a_constant) {
    const uint8_t four_zero_bytes[4] = {};
    builder.ForceVectorAlignment(sizeof(four_zero_bytes), 1, 16);
    buffers.push_back(anet_runtime::CreateBuffer(
        builder, builder.CreateVector(four_zero_bytes, sizeof(four_zero_bytes))));
  }

  const std::vector<int32_t> table_shape =
      damage == Damage::kRankAboveSix
          ? std::vector<int32_t>{1, 1, 1, 1, 1, 1, static_cast<int32_t>(kParameterCount)}
          : std::vector<int32_t>{static_cast<int32_t>(kParameterCount)};
  const std::vector<int32_t> one_shape = {1};
  const std::vector<float> index_scales = {IndexScaleFor(damage)};
  const auto index_zero_points = IndexZeroPoints(builder, damage);
  const auto index_quantization = anet_runtime::CreateQuantizationParameters(
      builder, 0, 0, builder.CreateVector(index_scales), index_zero_points);
  std::vector<flatbuffers::Offset<anet_runtime::Tensor>> tensors = {
      anet_runtime::CreateTensorDirect(
          builder, &table_shape, anet_runtime::TensorType_FLOAT32, 1, "table"),
      anet_runtime::CreateTensorDirect(
          builder, &one_shape, anet_runtime::TensorType_INT32,
          damage == Damage::kInputHoldsConstantData ? written_constant_buffer : 0, "index",
          index_quantization),
      anet_runtime::CreateTensorDirect(
          builder, &one_shape, anet_runtime::TensorType_FLOAT32,
          damage == Damage::kOutputHoldsConstantData ? written_constant_buffer : 2, "value"),
  };
  if (AddsExtraConstant(damage)) {
    // An unused constant, so only the load checks see it.
    tensors.push_back(anet_runtime::CreateTensorDirect(
        builder, &one_shape,
        damage == Damage::kConstantDataMisaligned
            ? anet_runtime::TensorType_INT64
            : anet_runtime::TensorType_BOOL,
        3, "extra"));
  }

  const int32_t first_input = damage == Damage::kOperatorInputOutOfRange ? 9 : 0;
  const std::vector<int32_t> operator_inputs = {first_input, 1};
  const std::vector<int32_t> operator_outputs = {2};
  const auto gather_options = anet_runtime::CreateGatherOptions(builder, 0, 0).Union();
  const std::vector<uint8_t> custom_options = CustomOptionsFor(damage);
  const std::vector<flatbuffers::Offset<anet_runtime::Operator>> operators = {
      anet_runtime::CreateOperatorDirect(
          builder, 0, damage == Damage::kOperatorWithoutInputs ? nullptr : &operator_inputs,
          damage == Damage::kOperatorWithoutOutputs ? nullptr : &operator_outputs,
          anet_runtime::BuiltinOptions_GatherOptions, gather_options,
          custom_options.empty() ? nullptr : &custom_options)};

  const std::vector<int32_t> subgraph_inputs = {1};
  const std::vector<int32_t> subgraph_outputs = {2};
  const std::vector<flatbuffers::Offset<anet_runtime::SubGraph>> subgraphs = {
      anet_runtime::CreateSubGraphDirect(
          builder,
          damage == Damage::kSubgraphWithoutTensors ? nullptr : &tensors,
          &subgraph_inputs, &subgraph_outputs, &operators, "main")};

  const bool custom = damage == Damage::kMissingCustomOperator ||
                      damage == Damage::kCustomOptionsNotAFlexBuffer ||
                      damage == Damage::kCustomOptionsRootMisaligned ||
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

// A one-operator model that negates a two-element bool vector.
size_t BuildLogicalNotModel() {
  flatbuffers::FlatBufferBuilder builder;
  const std::vector<flatbuffers::Offset<anet_runtime::Buffer>> buffers = {
      anet_runtime::CreateBuffer(builder)};
  const std::vector<int32_t> pair_shape = {2};
  const std::vector<flatbuffers::Offset<anet_runtime::Tensor>> tensors = {
      anet_runtime::CreateTensorDirect(builder, &pair_shape, anet_runtime::TensorType_BOOL, 0, "flags"),
      anet_runtime::CreateTensorDirect(builder, &pair_shape, anet_runtime::TensorType_BOOL, 0, "negated"),
  };
  const std::vector<int32_t> operator_inputs = {0};
  const std::vector<int32_t> operator_outputs = {1};
  const std::vector<flatbuffers::Offset<anet_runtime::Operator>> operators = {
      anet_runtime::CreateOperatorDirect(builder, 0, &operator_inputs, &operator_outputs)};
  const std::vector<flatbuffers::Offset<anet_runtime::SubGraph>> subgraphs = {
      anet_runtime::CreateSubGraphDirect(builder, &tensors, &operator_inputs, &operator_outputs,
                                         &operators, "main")};
  const std::vector<flatbuffers::Offset<anet_runtime::OperatorCode>> operator_codes = {
      anet_runtime::CreateOperatorCode(builder, anet_runtime::BuiltinOperator_LOGICAL_NOT, 0, 1,
                                       anet_runtime::BuiltinOperator_LOGICAL_NOT)};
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

// An image built with an operator list lacks the others; a model needing one is refused by the
// operator's name (specs/0133 BDG-2). A resolver holding only ADD stands for such a list.
void ABuiltInOperatorOutsideTheListIsNamed() {
  const size_t size = BuildGatherModel(Damage::kNone);
  ANET_CHECK(size > 0);
  anet_runtime::MicroMutableOpResolver<1> resolver;
  ANET_CHECK(resolver.AddAdd() == kAnetRuntimeOk);
  anet_micro_failure failure{};
  ANET_CHECK(!anet_micro::ModelOperatorsAreAvailable(*anet_runtime::GetModel(built_model), resolver,
                                                     failure));
  ANET_CHECK(failure.operator_code == anet_runtime::BuiltinOperator_GATHER);
  ANET_CHECK(std::strcmp(failure.operator_name, "GATHER") == 0);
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

// The misaligned cases prove nothing unless the builder really left the data
// misaligned.
void CheckMisalignedDataIsReallyMisaligned() {
  for (const Damage damage :
       {Damage::kZeroPointMisaligned, Damage::kConstantDataMisaligned}) {
    const size_t size = BuildGatherModel(damage);
    ANET_CHECK(size > 0);
    const anet_runtime::Model *model = anet_runtime::GetModel(built_model);
    const uint8_t *data =
        damage == Damage::kZeroPointMisaligned
            ? reinterpret_cast<const uint8_t *>(model->subgraphs()
                                                    ->Get(0)
                                                    ->tensors()
                                                    ->Get(1)
                                                    ->quantization()
                                                    ->zero_point()
                                                    ->data())
            : model->buffers()->Get(3)->data()->data();
    ANET_CHECK(reinterpret_cast<uintptr_t>(data) % alignof(int64_t) != 0);
  }
}

void EachContentRuleRefusesItsFault() {
  const Damage refused[] = {Damage::kOperatorWithoutInputs,
                            Damage::kOperatorWithoutOutputs,
                            Damage::kRankAboveSix,
                            Damage::kConstantDataShort,
                            Damage::kScaleNotANumber,
                            Damage::kScaleInfinite,
                            Damage::kScaleZero,
                            Damage::kScaleNegative,
                            Damage::kZeroPointOutsideItsType,
                            Damage::kCustomOptionsNotAFlexBuffer,
                            Damage::kCustomOptionsRootMisaligned,
                            Damage::kZeroPointMisaligned,
                            Damage::kConstantDataMisaligned,
                            Damage::kBoolConstantNotZeroOrOne,
                            Damage::kSubgraphWithoutTensors,
                            Damage::kOutputHoldsConstantData,
                            Damage::kInputHoldsConstantData};
  for (const Damage damage : refused) {
    const size_t size = BuildGatherModel(damage);
    ANET_CHECK(size > 0);
    anet_micro_model* model = nullptr;
    ANET_CHECK(LoadModel(built_model, size, &model, nullptr) == ANET_MICRO_ERROR_MODEL_INVALID);
  }
  CheckMisalignedDataIsReallyMisaligned();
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

void ABoolInputOutsideZeroAndOneIsRefused() {
  const size_t size = BuildLogicalNotModel();
  ANET_CHECK(size > 0);
  anet_micro_model* model = nullptr;
  ANET_CHECK(LoadModel(built_model, size, &model, nullptr) == ANET_MICRO_OK);
  const uint8_t valid_flags[2] = {0, 1};
  ANET_CHECK(anet_micro_write_input(model, 0, ANET_MICRO_TYPE_BOOL, valid_flags,
                                    sizeof(valid_flags)) == ANET_MICRO_OK);
  anet_micro_digest digest;
  ANET_CHECK(anet_micro_invoke(model, &digest) == ANET_MICRO_OK);
  uint8_t negated[2] = {9, 9};
  ANET_CHECK(anet_micro_read_output(model, 0, ANET_MICRO_TYPE_BOOL, negated, sizeof(negated)) ==
             ANET_MICRO_OK);
  ANET_CHECK(negated[0] == 1 && negated[1] == 0);
  const uint8_t invalid_flags[2] = {1, 2};
  ANET_CHECK(anet_micro_write_input(model, 0, ANET_MICRO_TYPE_BOOL, invalid_flags,
                                    sizeof(invalid_flags)) == ANET_MICRO_ERROR_TENSOR_MISMATCH);
  ANET_CHECK(anet_micro_unload(model) == ANET_MICRO_OK);
}

}  // namespace anet_micro_test
