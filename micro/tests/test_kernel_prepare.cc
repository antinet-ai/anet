// Models that pass every load check of anet-micro but that a kernel's prepare step must refuse
// with a status rather than abort or read past its tensors (specs/0070, HRD-6 and HRD-7). Each
// test also loads the same model without the fault, so the refusal is known to come from that
// one fault. They use the flatbuffer builder, which needs a heap, so they run on the host only.
#include <cstring>
#include <functional>
#include <optional>
#include <vector>

#include "check.h"
#include "fixtures.h"
#include "anet_runtime/micro/schema/schema_generated.h"
#include "test_list.h"

namespace anet_micro_test {
namespace {

constexpr int32_t kAbsentTensor = -1;

struct TensorDescription {
  std::vector<int32_t> shape;
  anet_runtime::TensorType type;
  // Empty for a tensor the runtime fills; otherwise the tensor's constant bytes.
  std::vector<uint8_t> constant_bytes;
  // Zero for a tensor without quantization.
  float scale;
};

using OptionsWriter = std::function<flatbuffers::Offset<void>(flatbuffers::FlatBufferBuilder&)>;

struct OneOperatorModel {
  anet_runtime::BuiltinOperator operator_code;
  std::vector<TensorDescription> tensors;
  std::vector<int32_t> operator_inputs;
  std::vector<int32_t> operator_outputs;
  anet_runtime::BuiltinOptions options_type;
  OptionsWriter write_options;
  // When absent, the model's inputs are the operator inputs that are not constants.
  std::optional<std::vector<int32_t>> model_inputs;
  // When present, the 32-bit words of an offline memory plan stored as the model's metadata.
  std::optional<std::vector<int32_t>> offline_plan;
  // When absent, the model's outputs are the operator's outputs.
  std::optional<std::vector<int32_t>> model_outputs;
};

alignas(16) uint8_t built_model[4096];

std::vector<uint8_t> FloatBytes(const std::vector<float>& values) {
  std::vector<uint8_t> bytes(values.size() * sizeof(float));
  std::memcpy(bytes.data(), values.data(), bytes.size());
  return bytes;
}

bool IsConstant(const OneOperatorModel& description, int32_t tensor_index) {
  return tensor_index != kAbsentTensor &&
         !description.tensors[static_cast<size_t>(tensor_index)].constant_bytes.empty();
}

size_t BuildOneOperatorModel(const OneOperatorModel& description) {
  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<anet_runtime::Buffer>> buffers = {
      anet_runtime::CreateBuffer(builder)};
  std::vector<flatbuffers::Offset<anet_runtime::Tensor>> tensors;
  for (const TensorDescription& tensor : description.tensors) {
    uint32_t buffer_index = 0;
    if (!tensor.constant_bytes.empty()) {
      buffer_index = static_cast<uint32_t>(buffers.size());
      buffers.push_back(
          anet_runtime::CreateBuffer(builder, builder.CreateVector(tensor.constant_bytes)));
    }
    flatbuffers::Offset<anet_runtime::QuantizationParameters> quantization = 0;
    if (tensor.scale != 0.0f) {
      const std::vector<float> scales = {tensor.scale};
      const std::vector<int64_t> zero_points = {0};
      quantization = anet_runtime::CreateQuantizationParameters(
          builder, 0, 0, builder.CreateVector(scales), builder.CreateVector(zero_points));
    }
    tensors.push_back(anet_runtime::CreateTensorDirect(builder, &tensor.shape, tensor.type,
                                                       buffer_index, "tensor", quantization));
  }

  // The model's own inputs are the operator inputs the runtime fills, as a converter writes them.
  std::vector<int32_t> subgraph_inputs;
  if (description.model_inputs) {
    subgraph_inputs = *description.model_inputs;
  } else {
    for (const int32_t input : description.operator_inputs) {
      if (input != kAbsentTensor && !IsConstant(description, input)) {
        subgraph_inputs.push_back(input);
      }
    }
  }
  const auto options = description.write_options ? description.write_options(builder)
                                                 : flatbuffers::Offset<void>(0);
  const std::vector<flatbuffers::Offset<anet_runtime::Operator>> operators = {
      anet_runtime::CreateOperatorDirect(builder, 0, &description.operator_inputs,
                                         &description.operator_outputs, description.options_type,
                                         options)};
  const std::vector<int32_t>& subgraph_outputs =
      description.model_outputs ? *description.model_outputs : description.operator_outputs;
  const std::vector<flatbuffers::Offset<anet_runtime::SubGraph>> subgraphs = {
      anet_runtime::CreateSubGraphDirect(builder, &tensors, &subgraph_inputs, &subgraph_outputs,
                                         &operators, "main")};
  const std::vector<flatbuffers::Offset<anet_runtime::OperatorCode>> operator_codes = {
      anet_runtime::CreateOperatorCode(builder, static_cast<int8_t>(description.operator_code),
                                       0, 1, description.operator_code)};
  std::vector<flatbuffers::Offset<anet_runtime::Metadata>> metadata;
  if (description.offline_plan) {
    const auto* plan_bytes = reinterpret_cast<const uint8_t*>(description.offline_plan->data());
    const std::vector<uint8_t> plan(plan_bytes,
                                    plan_bytes + description.offline_plan->size() * sizeof(int32_t));
    metadata.push_back(anet_runtime::CreateMetadataDirect(
        builder, "OfflineMemoryAllocation", static_cast<uint32_t>(buffers.size())));
    buffers.push_back(anet_runtime::CreateBuffer(builder, builder.CreateVector(plan)));
  }
  const auto model = anet_runtime::CreateModelDirect(builder, 3, &operator_codes, &subgraphs,
                                                     "test", &buffers, nullptr, &metadata);
  anet_runtime::FinishModelBuffer(builder, model);
  if (builder.GetSize() > sizeof(built_model)) {
    return 0;
  }
  std::memcpy(built_model, builder.GetBufferPointer(), builder.GetSize());
  return builder.GetSize();
}

anet_micro_status LoadAndUnload(const OneOperatorModel& description) {
  const size_t size = BuildOneOperatorModel(description);
  if (size == 0) {
    return ANET_MICRO_ERROR_ARGUMENT;
  }
  anet_micro_model* model = nullptr;
  const anet_micro_status loaded = LoadModel(built_model, size, &model, nullptr);
  if (loaded == ANET_MICRO_OK && anet_micro_unload(model) != ANET_MICRO_OK) {
    return ANET_MICRO_ERROR_ARGUMENT;
  }
  return loaded;
}

OneOperatorModel FloatAdd(const std::vector<int32_t>& second_shape,
                          const std::vector<int32_t>& output_shape) {
  return {anet_runtime::BuiltinOperator_ADD,
          {{{2}, anet_runtime::TensorType_FLOAT32, {}, 0.0f},
           {second_shape, anet_runtime::TensorType_FLOAT32, {}, 0.0f},
           {output_shape, anet_runtime::TensorType_FLOAT32, {}, 0.0f}},
          {0, 1},
          {2},
          anet_runtime::BuiltinOptions_AddOptions,
          [](flatbuffers::FlatBufferBuilder& builder) {
            return anet_runtime::CreateAddOptions(builder).Union();
          },
          std::nullopt,
          std::nullopt,
          std::nullopt};
}

OneOperatorModel BoolLogicalAnd(int32_t second_input) {
  return {anet_runtime::BuiltinOperator_LOGICAL_AND,
          {{{2}, anet_runtime::TensorType_BOOL, {}, 0.0f},
           {{2}, anet_runtime::TensorType_BOOL, {}, 0.0f},
           {{2}, anet_runtime::TensorType_BOOL, {}, 0.0f}},
          {0, second_input},
          {2},
          anet_runtime::BuiltinOptions_LogicalAndOptions,
          [](flatbuffers::FlatBufferBuilder& builder) {
            return anet_runtime::CreateLogicalAndOptions(builder).Union();
          },
          std::nullopt,
          std::nullopt,
          std::nullopt};
}

// A one-by-one float convolution of a four-by-four image.
OneOperatorModel FloatConvolution(int32_t stride) {
  return {anet_runtime::BuiltinOperator_CONV_2D,
          {{{1, 4, 4, 1}, anet_runtime::TensorType_FLOAT32, {}, 0.0f},
           {{1, 1, 1, 1}, anet_runtime::TensorType_FLOAT32, FloatBytes({1.0f}), 0.0f},
           {{1}, anet_runtime::TensorType_FLOAT32, FloatBytes({0.0f}), 0.0f},
           {{1, 4, 4, 1}, anet_runtime::TensorType_FLOAT32, {}, 0.0f}},
          {0, 1, 2},
          {3},
          anet_runtime::BuiltinOptions_Conv2DOptions,
          [stride](flatbuffers::FlatBufferBuilder& builder) {
            return anet_runtime::CreateConv2DOptions(builder, anet_runtime::Padding_VALID, stride,
                                                     stride)
                .Union();
          },
          std::nullopt,
          std::nullopt,
          std::nullopt};
}

// An int8 multiply whose output multiplier is input scale times input scale over output scale.
OneOperatorModel Int8Multiply(float output_scale) {
  return {anet_runtime::BuiltinOperator_MUL,
          {{{1}, anet_runtime::TensorType_INT8, {}, 1.0f},
           {{1}, anet_runtime::TensorType_INT8, {}, 1.0f},
           {{1}, anet_runtime::TensorType_INT8, {}, output_scale}},
          {0, 1},
          {2},
          anet_runtime::BuiltinOptions_MulOptions,
          [](flatbuffers::FlatBufferBuilder& builder) {
            return anet_runtime::CreateMulOptions(builder).Union();
          },
          std::nullopt,
          std::nullopt,
          std::nullopt};
}

// An IF that chooses between two branches, each doubling a two-float input with ADD. The else
// branch can be built without its output, as a branch with no operators.
size_t BuildIfModel(bool else_branch_has_output) {
  flatbuffers::FlatBufferBuilder builder;
  const std::vector<int32_t> pair_shape = {2};
  const std::vector<int32_t> one_shape = {1};
  const std::vector<flatbuffers::Offset<anet_runtime::Buffer>> buffers = {
      anet_runtime::CreateBuffer(builder)};
  const auto float_pair = [&](const char* name) {
    return anet_runtime::CreateTensorDirect(builder, &pair_shape,
                                            anet_runtime::TensorType_FLOAT32, 0, name);
  };
  const std::vector<flatbuffers::Offset<anet_runtime::Tensor>> main_tensors = {
      anet_runtime::CreateTensorDirect(builder, &one_shape, anet_runtime::TensorType_BOOL, 0,
                                       "condition"),
      float_pair("value"), float_pair("result")};
  const std::vector<int32_t> main_inputs = {0, 1};
  const std::vector<int32_t> main_outputs = {2};
  const std::vector<flatbuffers::Offset<anet_runtime::Operator>> main_operators = {
      anet_runtime::CreateOperatorDirect(builder, 1, &main_inputs, &main_outputs,
                                         anet_runtime::BuiltinOptions_IfOptions,
                                         anet_runtime::CreateIfOptions(builder, 1, 2).Union())};

  const std::vector<int32_t> branch_inputs = {0};
  const std::vector<int32_t> branch_outputs = {1};
  const std::vector<int32_t> no_outputs = {};
  const std::vector<int32_t> doubled_inputs = {0, 0};
  const auto branch_tensors = [&]() {
    return std::vector<flatbuffers::Offset<anet_runtime::Tensor>>{float_pair("in"),
                                                                  float_pair("out")};
  };
  const auto doubling = [&]() {
    return std::vector<flatbuffers::Offset<anet_runtime::Operator>>{
        anet_runtime::CreateOperatorDirect(builder, 0, &doubled_inputs, &branch_outputs,
                                           anet_runtime::BuiltinOptions_AddOptions,
                                           anet_runtime::CreateAddOptions(builder).Union())};
  };
  const std::vector<flatbuffers::Offset<anet_runtime::Tensor>> then_tensors = branch_tensors();
  const std::vector<flatbuffers::Offset<anet_runtime::Operator>> then_operators = doubling();
  const std::vector<flatbuffers::Offset<anet_runtime::Tensor>> else_tensors = branch_tensors();
  const std::vector<flatbuffers::Offset<anet_runtime::Operator>> else_operators =
      else_branch_has_output ? doubling()
                             : std::vector<flatbuffers::Offset<anet_runtime::Operator>>{};
  const std::vector<flatbuffers::Offset<anet_runtime::SubGraph>> subgraphs = {
      anet_runtime::CreateSubGraphDirect(builder, &main_tensors, &main_inputs, &main_outputs,
                                         &main_operators, "main"),
      anet_runtime::CreateSubGraphDirect(builder, &then_tensors, &branch_inputs,
                                         &branch_outputs, &then_operators, "then"),
      anet_runtime::CreateSubGraphDirect(builder, &else_tensors, &branch_inputs,
                                         else_branch_has_output ? &branch_outputs : &no_outputs,
                                         &else_operators, "else")};
  const std::vector<flatbuffers::Offset<anet_runtime::OperatorCode>> operator_codes = {
      anet_runtime::CreateOperatorCode(builder, anet_runtime::BuiltinOperator_ADD, 0, 1,
                                       anet_runtime::BuiltinOperator_ADD),
      anet_runtime::CreateOperatorCode(builder, anet_runtime::BuiltinOperator_IF, 0, 1,
                                       anet_runtime::BuiltinOperator_IF)};
  const auto model = anet_runtime::CreateModelDirect(builder, 3, &operator_codes, &subgraphs,
                                                     "test", &buffers);
  anet_runtime::FinishModelBuffer(builder, model);
  if (builder.GetSize() > sizeof(built_model)) {
    return 0;
  }
  std::memcpy(built_model, builder.GetBufferPointer(), builder.GetSize());
  return builder.GetSize();
}

// Runs the IF model with a condition and a two-float value, and reads its two-float result.
bool RunIfModel(anet_micro_model* model, bool condition, const float input[2], float output[2]) {
  anet_micro_digest digest;
  return anet_micro_write_input(model, 0, ANET_MICRO_TYPE_BOOL, &condition, sizeof(condition)) ==
             ANET_MICRO_OK &&
         anet_micro_write_input(model, 1, ANET_MICRO_TYPE_FLOAT32, input, 2 * sizeof(float)) ==
             ANET_MICRO_OK &&
         anet_micro_invoke(model, &digest) == ANET_MICRO_OK &&
         anet_micro_read_output(model, 0, ANET_MICRO_TYPE_FLOAT32, output, 2 * sizeof(float)) ==
             ANET_MICRO_OK;
}

}  // namespace

void AKernelMissingARequiredTensorIsRefused() {
  ANET_CHECK(LoadAndUnload(BoolLogicalAnd(1)) == ANET_MICRO_OK);
  // An absent optional tensor passes the load checks; LOGICAL_AND has no optional inputs.
  ANET_CHECK(LoadAndUnload(BoolLogicalAnd(kAbsentTensor)) == ANET_MICRO_ERROR_MODEL_INVALID);
}

void KernelShapesThatDisagreeAreRefused() {
  ANET_CHECK(LoadAndUnload(FloatAdd({1}, {2})) == ANET_MICRO_OK);
  ANET_CHECK(LoadAndUnload(FloatAdd({3}, {3})) == ANET_MICRO_ERROR_MODEL_INVALID);
}

void AZeroConvolutionStrideIsRefused() {
  ANET_CHECK(LoadAndUnload(FloatConvolution(1)) == ANET_MICRO_OK);
  ANET_CHECK(LoadAndUnload(FloatConvolution(0)) == ANET_MICRO_ERROR_MODEL_INVALID);
}

void AnOperatorReadingAnUnwrittenTensorIsRefused() {
  OneOperatorModel add = FloatAdd({2}, {2});
  add.model_inputs = std::vector<int32_t>{0, 1};
  ANET_CHECK(LoadAndUnload(add) == ANET_MICRO_OK);
  // The second input is the operator's own output, which nothing has written when it runs
  // (specs/0076, FUP-16).
  add.operator_inputs = {0, 2};
  add.model_inputs = std::vector<int32_t>{0};
  ANET_CHECK(LoadAndUnload(add) == ANET_MICRO_ERROR_MODEL_INVALID);
  // A built-in kernel is refused the same read when the model's offline plan places the tensor;
  // only a custom operator may be handed working memory that way.
  add.offline_plan = std::vector<int32_t>{1, 0, 3, 0, 16, 32};
  ANET_CHECK(LoadAndUnload(add) == ANET_MICRO_ERROR_MODEL_INVALID);
}

void AnInvalidOfflineMemoryPlanIsRefused() {
  OneOperatorModel add = FloatAdd({2}, {2});
  add.model_inputs = std::vector<int32_t>{0, 1};
  // Version, subgraph, offset count, then one offset per tensor; -1 leaves a tensor to the
  // runtime's own planner.
  add.offline_plan = std::vector<int32_t>{1, 0, 3, 0, 16, -1};
  ANET_CHECK(LoadAndUnload(add) == ANET_MICRO_OK);
  // Each fault alone (specs/0076, FUP-18): an offset before the arena, an offset off the arena's
  // 16-byte alignment, a count larger than the offsets stored, and a plan shorter than its header.
  add.offline_plan = std::vector<int32_t>{1, 0, 3, 0, -16, -1};
  ANET_CHECK(LoadAndUnload(add) == ANET_MICRO_ERROR_MODEL_INVALID);
  add.offline_plan = std::vector<int32_t>{1, 0, 3, 0, 8, -1};
  ANET_CHECK(LoadAndUnload(add) == ANET_MICRO_ERROR_MODEL_INVALID);
  add.offline_plan = std::vector<int32_t>{1, 0, 4, 0, 16, -1};
  ANET_CHECK(LoadAndUnload(add) == ANET_MICRO_ERROR_MODEL_INVALID);
  add.offline_plan = std::vector<int32_t>{1, 0};
  ANET_CHECK(LoadAndUnload(add) == ANET_MICRO_ERROR_MODEL_INVALID);
}

void AnOutOfRangeMultiplierIsRefused() {
  ANET_CHECK(LoadAndUnload(Int8Multiply(1.0f)) == ANET_MICRO_OK);
  // 1 x 1 / 1e-30 needs a left shift of about 100 bits; the arithmetic supports 31.
  ANET_CHECK(LoadAndUnload(Int8Multiply(1e-30f)) == ANET_MICRO_ERROR_MODEL_INVALID);
}

void AModelOutputNothingWritesIsRefused() {
  OneOperatorModel add = FloatAdd({2}, {2});
  add.tensors.push_back({{2}, anet_runtime::TensorType_FLOAT32, {}, 0.0f});
  add.model_outputs = std::vector<int32_t>{2};
  ANET_CHECK(LoadAndUnload(add) == ANET_MICRO_OK);
  // Tensor 3 is neither an input, a constant nor any operator's output (specs/0076, FUP-19).
  add.model_outputs = std::vector<int32_t>{2, 3};
  ANET_CHECK(LoadAndUnload(add) == ANET_MICRO_ERROR_MODEL_INVALID);
}

void AnOutputItsKernelNeverPreparesIsRefused() {
  OneOperatorModel add = FloatAdd({2}, {2});
  add.tensors.push_back({{2}, anet_runtime::TensorType_FLOAT32, {}, 0.0f});
  ANET_CHECK(LoadAndUnload(add) == ANET_MICRO_OK);
  // ADD writes one output; a second one listed would keep whatever the arena held
  // (specs/0076, FUP-20).
  add.operator_outputs = {2, 3};
  ANET_CHECK(LoadAndUnload(add) == ANET_MICRO_ERROR_MODEL_INVALID);
}

void AnIfBranchWithoutItsOutputIsRefused() {
  const size_t size = BuildIfModel(/*else_branch_has_output=*/true);
  ANET_CHECK(size > 0);
  anet_micro_model* model = nullptr;
  ANET_CHECK(LoadModel(built_model, size, &model, nullptr) == ANET_MICRO_OK);
  const float input[2] = {1.5f, -2.0f};
  for (const bool condition : {true, false}) {
    float output[2] = {};
    ANET_CHECK(RunIfModel(model, condition, input, output));
    ANET_CHECK(output[0] == 3.0f && output[1] == -4.0f);
  }
  ANET_CHECK(anet_micro_unload(model) == ANET_MICRO_OK);
  // An else branch with no output would leave IF's output unwritten whenever it runs
  // (specs/0076, FUP-20).
  const size_t faulty_size = BuildIfModel(/*else_branch_has_output=*/false);
  ANET_CHECK(faulty_size > 0);
  ANET_CHECK(LoadModel(built_model, faulty_size, &model, nullptr) ==
             ANET_MICRO_ERROR_MODEL_INVALID);
}

}  // namespace anet_micro_test
