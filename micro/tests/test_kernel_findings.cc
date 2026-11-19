// One test per root cause the Decode and detection post-processing fuzz targets found
// (specs/0076, FUP-4 and FUP-5). Each builds a one-operator model that passes every load check
// of anet-micro, beside the same model without the fault, and checks that the fault is refused
// with MODEL_INVALID or that the model gives the right answer. They use the flatbuffer builder,
// which needs a heap, so they run on the host only.
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "anet_runtime/micro/schema/schema_generated.h"
#include "check.h"
#include "fixtures.h"
#include "flatbuffers/flexbuffers.h"
#include "test_list.h"

namespace anet_micro_test {
namespace {

struct Tensor {
  std::vector<int32_t> shape;
  anet_runtime::TensorType type;
  // Empty for a tensor the runtime fills.
  std::vector<uint8_t> constant_bytes;
  // Starts the constant data four bytes past an eight-byte boundary, which the flatbuffer
  // verifier accepts; otherwise it is aligned to 16 bytes as converters write it.
  bool four_past_eight;
};

struct CustomModel {
  const char* custom_code;
  std::vector<uint8_t> custom_options;
  std::vector<Tensor> tensors;
  std::vector<int32_t> inputs;
  std::vector<int32_t> outputs;
};

constexpr const char* kDecode = "ANET_MICRO_RUNTIME_DECODE";
constexpr const char* kDetection = "TFLite_Detection_PostProcess";

alignas(16) uint8_t built_model[16384];

template <typename Value>
std::vector<uint8_t> BytesOf(const std::vector<Value>& values) {
  std::vector<uint8_t> bytes(values.size() * sizeof(Value));
  std::memcpy(bytes.data(), values.data(), bytes.size());
  return bytes;
}

std::vector<uint8_t> Concatenated(std::vector<uint8_t> first, const std::vector<uint8_t>& second) {
  first.insert(first.end(), second.begin(), second.end());
  return first;
}

flatbuffers::Offset<flatbuffers::Vector<uint8_t>> PlaceBytes(flatbuffers::FlatBufferBuilder& builder,
                                                            const Tensor& tensor) {
  const std::vector<uint8_t>& bytes = tensor.constant_bytes;
  if (!tensor.four_past_eight) {
    builder.ForceVectorAlignment(bytes.size(), 1, 16);
    return builder.CreateVector(bytes);
  }
  builder.PreAlign(bytes.size(), 8);
  builder.Pad(4);
  builder.StartVector(bytes.size(), 1, 1);
  builder.PushBytes(bytes.data(), bytes.size());
  return flatbuffers::Offset<flatbuffers::Vector<uint8_t>>(builder.EndVector(bytes.size()));
}

size_t Build(const CustomModel& description) {
  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<anet_runtime::Buffer>> buffers = {
      anet_runtime::CreateBuffer(builder)};
  std::vector<flatbuffers::Offset<anet_runtime::Tensor>> tensors;
  std::vector<int32_t> subgraph_inputs;
  for (size_t index = 0; index < description.tensors.size(); ++index) {
    const Tensor& tensor = description.tensors[index];
    uint32_t buffer_index = 0;
    if (!tensor.constant_bytes.empty()) {
      buffer_index = static_cast<uint32_t>(buffers.size());
      buffers.push_back(anet_runtime::CreateBuffer(builder, PlaceBytes(builder, tensor)));
    }
    tensors.push_back(
        anet_runtime::CreateTensorDirect(builder, &tensor.shape, tensor.type, buffer_index, "t"));
  }
  for (const int32_t input : description.inputs) {
    if (description.tensors[static_cast<size_t>(input)].constant_bytes.empty()) {
      subgraph_inputs.push_back(input);
    }
  }
  const std::vector<flatbuffers::Offset<anet_runtime::Operator>> operators = {
      anet_runtime::CreateOperatorDirect(builder, 0, &description.inputs, &description.outputs,
                                         anet_runtime::BuiltinOptions_NONE, 0,
                                         description.custom_options.empty()
                                             ? nullptr
                                             : &description.custom_options)};
  const std::vector<flatbuffers::Offset<anet_runtime::SubGraph>> subgraphs = {
      anet_runtime::CreateSubGraphDirect(builder, &tensors, &subgraph_inputs,
                                         &description.outputs, &operators, "main")};
  const std::vector<flatbuffers::Offset<anet_runtime::OperatorCode>> operator_codes = {
      anet_runtime::CreateOperatorCode(builder, anet_runtime::BuiltinOperator_CUSTOM,
                                       builder.CreateString(description.custom_code), 1,
                                       anet_runtime::BuiltinOperator_CUSTOM)};
  const auto model =
      anet_runtime::CreateModelDirect(builder, 3, &operator_codes, &subgraphs, "test", &buffers);
  anet_runtime::FinishModelBuffer(builder, model);
  if (builder.GetSize() > sizeof(built_model)) {
    return 0;
  }
  std::memcpy(built_model, builder.GetBufferPointer(), builder.GetSize());
  return builder.GetSize();
}

// Loads the model and, when it loads, runs it and reads output `output_index` into `output`.
anet_micro_status LoadAndRun(const CustomModel& description, size_t output_index,
                             anet_micro_type output_type, void* output, size_t output_bytes) {
  const size_t size = Build(description);
  if (size == 0) {
    return ANET_MICRO_ERROR_ARGUMENT;
  }
  anet_micro_model* model = nullptr;
  const anet_micro_status loaded = LoadModel(built_model, size, &model, nullptr);
  if (loaded != ANET_MICRO_OK) {
    return loaded;
  }
  anet_micro_digest digest;
  anet_micro_status status = anet_micro_invoke(model, &digest);
  if (status == ANET_MICRO_OK) {
    status = anet_micro_read_output(model, output_index, output_type, output, output_bytes);
  }
  if (anet_micro_unload(model) != ANET_MICRO_OK) {
    return ANET_MICRO_ERROR_ARGUMENT;
  }
  return status;
}

// The 16-byte header every Decode ancillary tensor starts with, followed by its table.
std::vector<uint8_t> Ancillary(uint8_t decode_type, uint8_t parameters, uint8_t stride,
                               const std::vector<uint8_t>& table) {
  std::vector<uint8_t> header(16, 0);
  header[0] = decode_type;
  header[1] = 1;
  header[4] = 1;
  header[5] = parameters;
  header[6] = stride;
  return Concatenated(header, table);
}

CustomModel OneDecode(const std::vector<uint8_t>& encoded, const std::vector<uint8_t>& ancillary,
                      const std::vector<int32_t>& output_shape, anet_runtime::TensorType output_type,
                      bool ancillary_four_past_eight = false) {
  return {kDecode,
          {},
          {{{static_cast<int32_t>(encoded.size())}, anet_runtime::TensorType_UINT8, encoded, false},
           {{static_cast<int32_t>(ancillary.size())},
            anet_runtime::TensorType_UINT8,
            ancillary,
            ancillary_four_past_eight},
           {output_shape, output_type, {}, false}},
          {0, 1},
          {2}};
}

constexpr uint8_t kLookupTable = 0;
constexpr uint8_t kHuffman = 1;
constexpr uint8_t kPrune = 2;

// Eight 2-bit indices 0 1 2 3 3 2 1 0 into a four-value table.
const std::vector<uint8_t> kTwoBitIndices = {0x1B, 0xE4};

// The Huffman test data of the runtime's own Decode tests: 16 symbols, an initial table of 8
// 16-bit entries and six sub-tables, and 64 symbols encoded in 32 bytes.
const std::vector<uint16_t> kHuffmanTable = {
    0x986D, 0x9861, 0x986A, 0x0005, 0x0806, 0x0809, 0x000E, 0x000F, 0x886F, 0x8868, 0x8864, 0x8864,
    0x9069, 0x9066, 0x8863, 0x8863, 0x0002, 0x906B, 0x8867, 0x886C, 0x8865, 0x8862, 0x8870, 0x886E};
const std::vector<uint8_t> kHuffmanEncoded = {
    0xF0, 0x0D, 0x79, 0xFC, 0x9C, 0x1A, 0x6E, 0x4C, 0x32, 0xAF, 0x29, 0xB3, 0x5D, 0xF6, 0x36, 0x02,
    0x50, 0x15, 0x8C, 0xA7, 0x95, 0xDB, 0x29, 0x68, 0x3F, 0xBA, 0xB7, 0xED, 0xB1, 0x19, 0xE2, 0xE0};
constexpr uint8_t kHuffmanInitialTableOfEight = 2 << 4;

// The detection post-processing test data of the runtime's own tests: six boxes, two classes
// and a background class.
const std::vector<float> kBoxes = {0, 0, 0, 0, 0, 1, 0, 0, 0, -1, 0, 0,
                                   0, 0, 0, 0, 0, 1, 0, 0, 0, 0,  0, 0};
const std::vector<float> kScores = {0., .9f, .8f,  0., .75f, .72f, 0., .6f, .5f,
                                    0., .93f, .95f, 0., .5f, .4f,  0., .3f, .2f};
const std::vector<float> kAnchors = {0.5f, 0.5f, 1, 1, 0.5f, 0.5f,  1, 1, 0.5f, 0.5f,   1, 1,
                                     0.5f, 10.5f, 1, 1, 0.5f, 10.5f, 1, 1, 0.5f, 100.5f, 1, 1};

struct DetectionSettings {
  int max_detections;
  int max_classes_per_detection;
  bool use_regular_nms;
  // Writes max_detections as a float, the way no converter does.
  bool max_detections_as_float;
};

std::vector<uint8_t> DetectionOptions(const DetectionSettings& settings) {
  flexbuffers::Builder options;
  options.Map([&]() {
    if (settings.max_detections_as_float) {
      options.Float("max_detections", static_cast<float>(settings.max_detections));
    } else {
      options.Int("max_detections", settings.max_detections);
    }
    options.Int("max_classes_per_detection", settings.max_classes_per_detection);
    options.Int("detections_per_class", 100);
    options.Bool("use_regular_nms", settings.use_regular_nms);
    options.Float("nms_score_threshold", 0.0f);
    options.Float("nms_iou_threshold", 0.5f);
    options.Int("num_classes", 2);
    options.Float("y_scale", 10.0f);
    options.Float("x_scale", 10.0f);
    options.Float("h_scale", 5.0f);
    options.Float("w_scale", 5.0f);
  });
  options.Finish();
  return options.GetBuffer();
}

CustomModel Detection(const DetectionSettings& settings, const std::vector<float>& boxes,
                      const std::vector<float>& scores, const std::vector<float>& anchors,
                      int32_t output_rows) {
  const auto box_count = static_cast<int32_t>(anchors.size() / 4);
  const anet_runtime::TensorType kFloat = anet_runtime::TensorType_FLOAT32;
  return {kDetection,
          DetectionOptions(settings),
          {{{1, box_count, 4}, kFloat, BytesOf(boxes), false},
           {{1, box_count, 3}, kFloat, BytesOf(scores), false},
           {{box_count, 4}, kFloat, BytesOf(anchors), false},
           {{1, output_rows, 4}, kFloat, {}, false},
           {{1, output_rows}, kFloat, {}, false},
           {{1, output_rows}, kFloat, {}, false},
           {{1}, kFloat, {}, false}},
          {0, 1, 2},
          {3, 4, 5, 6}};
}

bool FloatsEqual(const std::vector<float>& expected, const float* actual) {
  for (size_t index = 0; index < expected.size(); ++index) {
    if (std::fabs(expected[index] - actual[index]) > 1e-5f) {
      return false;
    }
  }
  return true;
}

}  // namespace

void ALookupTableIndexPastItsValuesIsRefused() {
  int8_t decoded[8];
  const std::vector<uint8_t> four_values = {10, 20, 30, 40};
  ANET_CHECK(LoadAndRun(OneDecode(kTwoBitIndices, Ancillary(kLookupTable, 2, 4, four_values), {8},
                                  anet_runtime::TensorType_INT8),
                        0, ANET_MICRO_TYPE_INT8, decoded, sizeof(decoded)) == ANET_MICRO_OK);
  const int8_t expected[8] = {10, 20, 30, 40, 40, 30, 20, 10};
  ANET_CHECK(std::memcmp(decoded, expected, sizeof(expected)) == 0);
  // Index 3 with three values per channel.
  ANET_CHECK(LoadAndRun(OneDecode(kTwoBitIndices, Ancillary(kLookupTable, 2, 3, four_values), {8},
                                  anet_runtime::TensorType_INT8),
                        0, ANET_MICRO_TYPE_INT8, decoded,
                        sizeof(decoded)) == ANET_MICRO_ERROR_MODEL_INVALID);
  // Four values per channel, but only three in the table.
  ANET_CHECK(LoadAndRun(OneDecode(kTwoBitIndices, Ancillary(kLookupTable, 2, 4, {10, 20, 30}), {8},
                                  anet_runtime::TensorType_INT8),
                        0, ANET_MICRO_TYPE_INT8, decoded,
                        sizeof(decoded)) == ANET_MICRO_ERROR_MODEL_INVALID);
  // Eight 2-bit indices need two bytes.
  ANET_CHECK(LoadAndRun(OneDecode({0x1B}, Ancillary(kLookupTable, 2, 4, four_values), {8},
                                  anet_runtime::TensorType_INT8),
                        0, ANET_MICRO_TYPE_INT8, decoded,
                        sizeof(decoded)) == ANET_MICRO_ERROR_MODEL_INVALID);
}

void ABoolDecodeTableOutsideZeroAndOneIsRefused() {
  bool decoded[8];
  ANET_CHECK(LoadAndRun(OneDecode({0x55}, Ancillary(kLookupTable, 1, 2, {0, 1}), {8},
                                  anet_runtime::TensorType_BOOL),
                        0, ANET_MICRO_TYPE_BOOL, decoded, sizeof(decoded)) == ANET_MICRO_OK);
  ANET_CHECK(!decoded[0] && decoded[1] && !decoded[6] && decoded[7]);
  ANET_CHECK(LoadAndRun(OneDecode({0x55}, Ancillary(kLookupTable, 1, 2, {0, 2}), {8},
                                  anet_runtime::TensorType_BOOL),
                        0, ANET_MICRO_TYPE_BOOL, decoded,
                        sizeof(decoded)) == ANET_MICRO_ERROR_MODEL_INVALID);
  // Prune keeps the values of the set mask bits: four here.
  ANET_CHECK(LoadAndRun(OneDecode({0x55}, Ancillary(kPrune, 0, 0, {1, 1, 1, 2}), {8},
                                  anet_runtime::TensorType_BOOL),
                        0, ANET_MICRO_TYPE_BOOL, decoded,
                        sizeof(decoded)) == ANET_MICRO_ERROR_MODEL_INVALID);
}

void AMisalignedDecodeTableIsRefused() {
  int64_t decoded[2];
  const std::vector<uint8_t> two_values = BytesOf(std::vector<int64_t>{5, 7});
  // Indices 0 and 1 of a two-value int64 table.
  const CustomModel aligned = OneDecode({0x40}, Ancillary(kLookupTable, 1, 2, two_values), {2},
                                        anet_runtime::TensorType_INT64);
  ANET_CHECK(LoadAndRun(aligned, 0, ANET_MICRO_TYPE_INT64, decoded, sizeof(decoded)) ==
             ANET_MICRO_OK);
  ANET_CHECK(decoded[0] == 5 && decoded[1] == 7);
  const CustomModel misaligned = OneDecode({0x40}, Ancillary(kLookupTable, 1, 2, two_values), {2},
                                           anet_runtime::TensorType_INT64, true);
  ANET_CHECK(LoadAndRun(misaligned, 0, ANET_MICRO_TYPE_INT64, decoded, sizeof(decoded)) ==
             ANET_MICRO_ERROR_MODEL_INVALID);
}

void AHuffmanCodewordPastItsTablesIsRefused() {
  int8_t decoded[64];
  const std::vector<uint8_t> table = BytesOf(kHuffmanTable);
  ANET_CHECK(LoadAndRun(OneDecode(kHuffmanEncoded,
                                  Ancillary(kHuffman, kHuffmanInitialTableOfEight, 0, table), {64},
                                  anet_runtime::TensorType_INT8),
                        0, ANET_MICRO_TYPE_INT8, decoded, sizeof(decoded)) == ANET_MICRO_OK);
  ANET_CHECK(decoded[0] == 'n' && decoded[1] == 'm' && decoded[3] == 'a' && decoded[63] == 'p');
  // Only the initial table: its entries 3 to 7 point at sub-tables that are not there.
  const std::vector<uint8_t> initial_table_only(table.begin(), table.begin() + 16);
  ANET_CHECK(LoadAndRun(OneDecode(kHuffmanEncoded,
                                  Ancillary(kHuffman, kHuffmanInitialTableOfEight, 0,
                                            initial_table_only),
                                  {64}, anet_runtime::TensorType_INT8),
                        0, ANET_MICRO_TYPE_INT8, decoded,
                        sizeof(decoded)) == ANET_MICRO_ERROR_MODEL_INVALID);
  // 64 symbols do not fit in the first 8 bytes of codewords.
  const std::vector<uint8_t> short_codewords(kHuffmanEncoded.begin(), kHuffmanEncoded.begin() + 8);
  ANET_CHECK(LoadAndRun(OneDecode(short_codewords,
                                  Ancillary(kHuffman, kHuffmanInitialTableOfEight, 0, table), {64},
                                  anet_runtime::TensorType_INT8),
                        0, ANET_MICRO_TYPE_INT8, decoded,
                        sizeof(decoded)) == ANET_MICRO_ERROR_MODEL_INVALID);
}

void APruneMaskPastItsValuesIsRefused() {
  int8_t decoded[16];
  // Eight set bits keep eight values; the other eight elements take the zero point, 0.
  const std::vector<uint8_t> mask = {0xA5, 0x5A};
  const std::vector<uint8_t> eight_values = {1, 2, 3, 4, 5, 6, 7, 8};
  ANET_CHECK(LoadAndRun(OneDecode(mask, Ancillary(kPrune, 0, 0, eight_values), {16},
                                  anet_runtime::TensorType_INT8),
                        0, ANET_MICRO_TYPE_INT8, decoded, sizeof(decoded)) == ANET_MICRO_OK);
  const int8_t expected[16] = {1, 0, 2, 0, 0, 3, 0, 4, 0, 5, 0, 6, 7, 0, 8, 0};
  ANET_CHECK(std::memcmp(decoded, expected, sizeof(expected)) == 0);
  const std::vector<uint8_t> seven_values(eight_values.begin(), eight_values.end() - 1);
  ANET_CHECK(LoadAndRun(OneDecode(mask, Ancillary(kPrune, 0, 0, seven_values), {16},
                                  anet_runtime::TensorType_INT8),
                        0, ANET_MICRO_TYPE_INT8, decoded,
                        sizeof(decoded)) == ANET_MICRO_ERROR_MODEL_INVALID);
  ANET_CHECK(LoadAndRun(OneDecode({0xA5}, Ancillary(kPrune, 0, 0, eight_values), {16},
                                  anet_runtime::TensorType_INT8),
                        0, ANET_MICRO_TYPE_INT8, decoded,
                        sizeof(decoded)) == ANET_MICRO_ERROR_MODEL_INVALID);
}

void ADetectionOptionOfAnotherTypeIsRefused() {
  float scores[3];
  ANET_CHECK(LoadAndRun(Detection({3, 1, false, false}, kBoxes, kScores, kAnchors, 3), 2,
                        ANET_MICRO_TYPE_FLOAT32, scores, sizeof(scores)) == ANET_MICRO_OK);
  ANET_CHECK(FloatsEqual({.95f, .9f, .3f}, scores));
  ANET_CHECK(LoadAndRun(Detection({3, 1, false, true}, kBoxes, kScores, kAnchors, 3), 2,
                        ANET_MICRO_TYPE_FLOAT32, scores,
                        sizeof(scores)) == ANET_MICRO_ERROR_MODEL_INVALID);
}

void TwoClassesPerDetectionFillOneRowPerBox() {
  const CustomModel model = Detection({3, 2, false, false}, kBoxes, kScores, kAnchors, 6);
  float classes[6];
  float scores[6];
  float count = 0.0f;
  ANET_CHECK(LoadAndRun(model, 1, ANET_MICRO_TYPE_FLOAT32, classes, sizeof(classes)) ==
             ANET_MICRO_OK);
  ANET_CHECK(LoadAndRun(model, 2, ANET_MICRO_TYPE_FLOAT32, scores, sizeof(scores)) ==
             ANET_MICRO_OK);
  ANET_CHECK(LoadAndRun(model, 3, ANET_MICRO_TYPE_FLOAT32, &count, sizeof(count)) ==
             ANET_MICRO_OK);
  ANET_CHECK(FloatsEqual({1, 0, 0, 1, 0, 1}, classes));
  ANET_CHECK(FloatsEqual({.95f, .93f, .9f, .8f, .3f, .2f}, scores));
  ANET_CHECK(count == 3.0f);
}

void ANotANumberScoreRanksBelowEveryNumber() {
  // The fourth box's first class is NaN; its second class, 0.95, is still the best score.
  std::vector<float> scores_with_nan = kScores;
  scores_with_nan[10] = std::numeric_limits<float>::quiet_NaN();
  float classes[3];
  float scores[3];
  const CustomModel model = Detection({3, 1, false, false}, kBoxes, scores_with_nan, kAnchors, 3);
  ANET_CHECK(LoadAndRun(model, 1, ANET_MICRO_TYPE_FLOAT32, classes, sizeof(classes)) ==
             ANET_MICRO_OK);
  ANET_CHECK(LoadAndRun(model, 2, ANET_MICRO_TYPE_FLOAT32, scores, sizeof(scores)) ==
             ANET_MICRO_OK);
  ANET_CHECK(FloatsEqual({1, 0, 0}, classes));
  ANET_CHECK(FloatsEqual({.95f, .9f, .3f}, scores));
}

void RegularSuppressionOfOneBoxKeepsTheBestClass() {
  // One box and one detection: the second class's selection makes two candidates for one slot,
  // which overran the sort's scratch space by one entry.
  const CustomModel model =
      Detection({1, 1, true, false}, {0, 0, 0, 0}, {0.0f, 0.3f, 0.7f}, {0.5f, 0.5f, 1, 1}, 1);
  float detected_class = -1.0f;
  float score = 0.0f;
  ANET_CHECK(LoadAndRun(model, 1, ANET_MICRO_TYPE_FLOAT32, &detected_class,
                        sizeof(detected_class)) == ANET_MICRO_OK);
  ANET_CHECK(LoadAndRun(model, 2, ANET_MICRO_TYPE_FLOAT32, &score, sizeof(score)) ==
             ANET_MICRO_OK);
  ANET_CHECK(detected_class == 1.0f && std::fabs(score - 0.7f) < 1e-6f);
}

}  // namespace anet_micro_test
