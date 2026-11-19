// libFuzzer target for detection post-processing, the operator every object detector ends with
// (specs/0076, FUP-3). The fuzz input is read front to back as:
//
//   2 bytes   which option keys are present, one bit each in kOptionKeys order
//   per present key:
//     1 byte  value kind, value % 4: int32 (4 bytes follow), small int (1 byte, as int8),
//             float (4 bytes), bool (1 byte, bit 0)
//   1 byte    options form: bit 0 replaces the map with raw bytes, 2 bytes count % 512 and the
//             bytes
//   1 byte    boxes, value % 33
//   1 byte    box encoding width, value % 8
//   1 byte    classes with background, value % 10
//   1 byte    detections each output holds, value % 64
//   1 byte    shape damage, value % 8: 0 to 3 none, 4 to 7 one ShapeDamage each
//   1 byte    inputs: bit 0 box encodings constant, bit 1 class predictions constant, bit 2
//             anchors constant, bit 3 class predictions typed uint8 instead of float
//   per constant input, in input order: its element bytes
//   the rest  bytes for the run-time inputs
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "built_model.h"
#include "flatbuffers/flexbuffers.h"

namespace {

// Every key the kernel reads from its options (kernels/detection_postprocess.cc).
const char* const kOptionKeys[] = {
    "max_detections",      "max_classes_per_detection", "detections_per_class",
    "use_regular_nms",     "nms_score_threshold",       "nms_iou_threshold",
    "num_classes",         "y_scale",                   "x_scale",
    "h_scale",             "w_scale",
};

constexpr size_t kRawOptionByteChoices = 512;
constexpr uint8_t kBoxChoices = 33;
constexpr uint8_t kBoxWidthChoices = 8;
constexpr uint8_t kClassChoices = 10;
constexpr uint8_t kDetectionChoices = 64;
constexpr int32_t kCoordinatesPerBox = 4;

enum class OptionKind { kInt32, kSmallInt, kFloat, kBool };

enum class ShapeDamage {
  kNone,
  kBoxBatchOfTwo,
  kAnchorsThreeWide,
  kOneClassRowTooMany,
  kBoxEncodingsRankTwo,
};

// Half the inputs keep the shapes the kernel accepts, so most runs get past prepare.
ShapeDamage ShapeDamageFrom(uint8_t value) {
  const uint8_t choice = value % 8;
  if (choice < 4) {
    return ShapeDamage::kNone;
  }
  return static_cast<ShapeDamage>(choice - 3);
}

std::vector<uint8_t> OptionsFrom(anet_micro_fuzz::FuzzedFields& fields) {
  const uint16_t present_keys = fields.TakeUint16();
  flexbuffers::Builder options;
  options.Map([&]() {
    for (size_t key = 0; key < sizeof(kOptionKeys) / sizeof(kOptionKeys[0]); ++key) {
      if ((present_keys & (1u << key)) == 0) {
        continue;
      }
      switch (static_cast<OptionKind>(fields.TakeByte() % 4)) {
        case OptionKind::kInt32:
          options.Int(kOptionKeys[key], static_cast<int32_t>(fields.TakeUint32()));
          break;
        case OptionKind::kSmallInt:
          options.Int(kOptionKeys[key], static_cast<int8_t>(fields.TakeByte()));
          break;
        case OptionKind::kFloat:
          options.Float(kOptionKeys[key], fields.TakeFloat());
          break;
        case OptionKind::kBool:
          options.Bool(kOptionKeys[key], (fields.TakeByte() & 1) != 0);
          break;
      }
    }
  });
  options.Finish();
  if ((fields.TakeByte() & 1) != 0) {
    return fields.TakeBytes(fields.TakeUint16() % kRawOptionByteChoices);
  }
  return options.GetBuffer();
}

size_t ElementCount(const std::vector<int32_t>& shape) {
  size_t count = 1;
  for (const int32_t dimension : shape) {
    count *= static_cast<size_t>(dimension);
  }
  return count;
}

anet_micro_fuzz::TensorSpec FloatTensor(std::vector<int32_t> shape) {
  anet_micro_fuzz::TensorSpec tensor;
  tensor.shape = std::move(shape);
  tensor.type = anet_runtime::TensorType_FLOAT32;
  tensor.is_constant = false;
  tensor.placement = anet_micro_fuzz::ConstantPlacement::kAlignedToSixteen;
  tensor.quantized_dimension = 0;
  return tensor;
}

void MakeConstantFrom(anet_micro_fuzz::FuzzedFields& fields, anet_micro_fuzz::TensorSpec& tensor) {
  const size_t element_bytes = tensor.type == anet_runtime::TensorType_UINT8 ? 1 : sizeof(float);
  tensor.is_constant = true;
  tensor.constant_bytes = fields.TakeBytes(ElementCount(tensor.shape) * element_bytes);
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  anet_micro_fuzz::FuzzedFields fields(data, size);
  anet_micro_fuzz::CustomOperatorSpec detection;
  // The name converters give this operator; the runtime registers it under the same name.
  detection.custom_code = "TFLite_Detection_PostProcess";
  detection.custom_options = OptionsFrom(fields);

  const int32_t boxes = fields.TakeByte() % kBoxChoices;
  const int32_t box_width = fields.TakeByte() % kBoxWidthChoices;
  const int32_t classes_with_background = fields.TakeByte() % kClassChoices;
  const int32_t detections = fields.TakeByte() % kDetectionChoices;
  const ShapeDamage damage = ShapeDamageFrom(fields.TakeByte());
  const uint8_t input_flags = fields.TakeByte();

  std::vector<int32_t> box_shape = {1, boxes, box_width};
  std::vector<int32_t> class_shape = {1, boxes, classes_with_background};
  std::vector<int32_t> anchor_shape = {boxes, kCoordinatesPerBox};
  switch (damage) {
    case ShapeDamage::kBoxBatchOfTwo:
      box_shape[0] = 2;
      break;
    case ShapeDamage::kAnchorsThreeWide:
      anchor_shape[1] = kCoordinatesPerBox - 1;
      break;
    case ShapeDamage::kOneClassRowTooMany:
      class_shape[1] = boxes + 1;
      break;
    case ShapeDamage::kBoxEncodingsRankTwo:
      box_shape = {boxes, box_width};
      break;
    case ShapeDamage::kNone:
      break;
  }

  std::vector<anet_micro_fuzz::TensorSpec> tensors = {
      FloatTensor(box_shape),
      FloatTensor(class_shape),
      FloatTensor(anchor_shape),
      FloatTensor({1, detections, kCoordinatesPerBox}),
      FloatTensor({1, detections}),
      FloatTensor({1, detections}),
      FloatTensor({1}),
  };
  if ((input_flags & 8) != 0) {
    tensors[1].type = anet_runtime::TensorType_UINT8;
  }
  for (size_t input = 0; input < 3; ++input) {
    if ((input_flags & (1u << input)) != 0) {
      MakeConstantFrom(fields, tensors[input]);
    }
  }
  if (fields.RanPastTheEnd()) {
    return -1;
  }
  detection.inputs = {0, 1, 2};
  detection.outputs = {3, 4, 5, 6};
  const anet_micro_fuzz::BuiltModel model =
      anet_micro_fuzz::BuildOneCustomOperatorModel(tensors, detection);
  anet_micro_fuzz::LoadWriteInvokeUnload(model, fields.Rest(), fields.RestSize());
  return 0;
}
