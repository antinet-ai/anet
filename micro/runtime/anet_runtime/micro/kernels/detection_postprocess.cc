#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/flatbuffer_utils.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_utils.h"
#include "flatbuffers/flexbuffers.h"
#include "anet_runtime/micro/kernels/internal/memory_copy.h"

namespace anet_runtime {
namespace micro {
namespace {

/**
 * This version of detection_postprocess is specific to Antinet micro runtime. It
 * contains the following differences between the Antinet runtime version:
 *
 * 1.) Temporaries (temporary tensors) - Micro use instead scratch buffer API.
 * 2.) Output dimensions - the Antinet runtime version does not support undefined out
 * dimensions. So model must have static out dimensions.
 */

// Input tensors
constexpr int kInputTensorBoxEncodings = 0;
constexpr int kInputTensorClassPredictions = 1;
constexpr int kInputTensorAnchors = 2;

// Output tensors
constexpr int kOutputTensorDetectionBoxes = 0;
constexpr int kOutputTensorDetectionClasses = 1;
constexpr int kOutputTensorDetectionScores = 2;
constexpr int kOutputTensorNumDetections = 3;

constexpr int kNumCoordBox = 4;
constexpr int kBatchSize = 1;

constexpr int kNumDetectionsPerClass = 100;

// Object Detection model produces axis-aligned boxes in two formats:
// BoxCorner represents the lower left corner (xmin, ymin) and
// the upper right corner (xmax, ymax).
// CenterSize represents the center (xcenter, ycenter), height and width.
// BoxCornerEncoding and CenterSizeEncoding are related as follows:
// ycenter = y / y_scale * anchor.h + anchor.y;
// xcenter = x / x_scale * anchor.w + anchor.x;
// half_h = 0.5*exp(h/ h_scale)) * anchor.h;
// half_w = 0.5*exp(w / w_scale)) * anchor.w;
// ymin = ycenter - half_h
// ymax = ycenter + half_h
// xmin = xcenter - half_w
// xmax = xcenter + half_w
struct BoxCornerEncoding {
  float ymin;
  float xmin;
  float ymax;
  float xmax;
};

struct CenterSizeEncoding {
  float y;
  float x;
  float h;
  float w;
};
// We make sure that the memory allocations are contiguous with static_assert.
static_assert(sizeof(BoxCornerEncoding) == sizeof(float) * kNumCoordBox,
              "Size of BoxCornerEncoding is 4 float values");
static_assert(sizeof(CenterSizeEncoding) == sizeof(float) * kNumCoordBox,
              "Size of CenterSizeEncoding is 4 float values");

struct OpData {
  int max_detections;
  int max_classes_per_detection;  // Fast Non-Max-Suppression
  int detections_per_class;       // Regular Non-Max-Suppression
  float non_max_suppression_score_threshold;
  float intersection_over_union_threshold;
  int num_classes;
  bool use_regular_non_max_suppression;
  CenterSizeEncoding scale_values;

  // Scratch buffers indexes
  int active_candidate_idx;
  int decoded_boxes_idx;
  int scores_idx;
  int score_buffer_idx;
  int keep_scores_idx;
  int scores_after_regular_non_max_suppression_idx;
  int sorted_values_idx;
  int keep_indices_idx;
  int sorted_indices_idx;
  int buffer_idx;
  int selected_idx;

  // Cached tensor scale and zero point values for quantized operations
  AnetRuntimeQuantizationParams input_box_encodings;
  AnetRuntimeQuantizationParams input_class_predictions;
  AnetRuntimeQuantizationParams input_anchors;
};

// Converters write every setting with the type the kernel reads it as. FlexBuffers' own
// conversions between types are undefined for a float outside the target's range, so a setting
// stored as another type or outside the kernel's range refuses the operator (specs/0076).
bool ReadIntegerOption(const flexbuffers::Map& options, const char* key,
                       int* value) {
  const flexbuffers::Reference option = options[key];
  if (option.IsInt()) {
    const int64_t stored = option.AsInt64();
    if (stored < std::numeric_limits<int>::min() ||
        stored > std::numeric_limits<int>::max()) {
      return false;
    }
    *value = static_cast<int>(stored);
    return true;
  }
  if (option.IsUInt()) {
    const uint64_t stored = option.AsUInt64();
    if (stored > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
      return false;
    }
    *value = static_cast<int>(stored);
    return true;
  }
  return false;
}

bool ReadFloatOption(const flexbuffers::Map& options, const char* key,
                     float* value) {
  const flexbuffers::Reference option = options[key];
  if (!option.IsNumeric()) {
    return false;
  }
  const double stored = option.AsDouble();
  if (!std::isfinite(stored) ||
      std::fabs(stored) >
          static_cast<double>(std::numeric_limits<float>::max())) {
    return false;
  }
  *value = static_cast<float>(stored);
  return true;
}

bool ReadBoolOption(const flexbuffers::Map& options, const char* key,
                    bool* value) {
  const flexbuffers::Reference option = options[key];
  if (!option.IsBool() && !option.IsIntOrUint()) {
    return false;
  }
  *value = option.AsBool();
  return true;
}

void* DetectionPostProcessInit(AnetRuntimeContext* context, const char* buffer,
                               size_t length) {
  OpData* op_data = nullptr;

  const uint8_t* buffer_t = reinterpret_cast<const uint8_t*>(buffer);
  if (!anet_runtime::FlexbufferHoldsVectorOf(buffer_t, length, 0)) {
    return nullptr;
  }
  const flexbuffers::Map& m = flexbuffers::GetRoot(buffer_t, length).AsMap();
  op_data = reinterpret_cast<OpData*>(
      context->AllocatePersistentBuffer(context, sizeof(OpData)));
  if (op_data == nullptr) {
    return nullptr;
  }

  if (!ReadIntegerOption(m, "max_detections", &op_data->max_detections) ||
      !ReadIntegerOption(m, "max_classes_per_detection",
                         &op_data->max_classes_per_detection) ||
      !ReadFloatOption(m, "nms_score_threshold",
                       &op_data->non_max_suppression_score_threshold) ||
      !ReadFloatOption(m, "nms_iou_threshold",
                       &op_data->intersection_over_union_threshold) ||
      !ReadIntegerOption(m, "num_classes", &op_data->num_classes) ||
      !ReadFloatOption(m, "y_scale", &op_data->scale_values.y) ||
      !ReadFloatOption(m, "x_scale", &op_data->scale_values.x) ||
      !ReadFloatOption(m, "h_scale", &op_data->scale_values.h) ||
      !ReadFloatOption(m, "w_scale", &op_data->scale_values.w)) {
    return nullptr;
  }
  op_data->detections_per_class = kNumDetectionsPerClass;
  if (!m["detections_per_class"].IsNull() &&
      !ReadIntegerOption(m, "detections_per_class",
                         &op_data->detections_per_class)) {
    return nullptr;
  }
  op_data->use_regular_non_max_suppression = false;
  if (!m["use_regular_nms"].IsNull() &&
      !ReadBoolOption(m, "use_regular_nms",
                      &op_data->use_regular_non_max_suppression)) {
    return nullptr;
  }

  return op_data;
}

AnetRuntimeStatus DetectionPostProcessPrepare(AnetRuntimeContext* context,
                                         AnetRuntimeNode* node) {
  auto* op_data = static_cast<OpData*>(node->user_data);
  ANET_RUNTIME_ENSURE(context, op_data != nullptr);

  MicroContext* micro_context = GetMicroContext(context);

  // Inputs: box_encodings, scores, anchors
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 3);
  AnetRuntimeTensor* input_box_encodings =
      micro_context->AllocateTempInputTensor(node, kInputTensorBoxEncodings);
  ANET_RUNTIME_ENSURE(context, input_box_encodings != nullptr);
  AnetRuntimeTensor* input_class_predictions =
      micro_context->AllocateTempInputTensor(node,
                                             kInputTensorClassPredictions);
  ANET_RUNTIME_ENSURE(context, input_class_predictions != nullptr);
  AnetRuntimeTensor* input_anchors =
      micro_context->AllocateTempInputTensor(node, kInputTensorAnchors);
  ANET_RUNTIME_ENSURE(context, input_anchors != nullptr);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(input_box_encodings), 3);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(input_class_predictions), 3);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(input_anchors), 2);

  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 4);
  const int num_boxes = input_box_encodings->dims->data[1];
  const int num_classes = op_data->num_classes;

  // Evaluation reads every box, anchor and score as a float laid out by
  // these shapes, and writes max_detections results per category.
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input_box_encodings->type,
                               kAnetRuntimeFloat32);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input_class_predictions->type,
                               kAnetRuntimeFloat32);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input_anchors->type,
                               kAnetRuntimeFloat32);
  ANET_RUNTIME_ENSURE_EQ(context, input_box_encodings->dims->data[0],
                         kBatchSize);
  ANET_RUNTIME_ENSURE(context,
                      input_box_encodings->dims->data[2] >= kNumCoordBox);
  ANET_RUNTIME_ENSURE_EQ(context, input_class_predictions->dims->data[0],
                         kBatchSize);
  ANET_RUNTIME_ENSURE_EQ(context, input_class_predictions->dims->data[1],
                         num_boxes);
  ANET_RUNTIME_ENSURE_EQ(context, input_anchors->dims->data[0], num_boxes);
  ANET_RUNTIME_ENSURE_EQ(context, input_anchors->dims->data[1], kNumCoordBox);
  const int num_classes_with_background =
      input_class_predictions->dims->data[2];
  ANET_RUNTIME_ENSURE(context, num_classes >= 1);
  ANET_RUNTIME_ENSURE(context,
                      num_classes_with_background >= num_classes &&
                          num_classes_with_background - num_classes <= 1);
  ANET_RUNTIME_ENSURE(context, op_data->max_detections >= 1);
  ANET_RUNTIME_ENSURE(context, op_data->max_classes_per_detection >= 1);
  ANET_RUNTIME_ENSURE(context, op_data->detections_per_class >= 1);
  const int64_t categories_per_detection =
      op_data->use_regular_non_max_suppression
          ? 1
          : std::min(op_data->max_classes_per_detection, num_classes);
  const int64_t detection_count =
      op_data->max_detections * categories_per_detection;
  // Regular suppression collects up to max_detections earlier results plus one
  // class's selection of up to num_boxes before trimming.
  const int64_t candidate_capacity =
      std::max(static_cast<int64_t>(op_data->max_detections) * num_boxes,
               static_cast<int64_t>(op_data->max_detections) + num_boxes);
  const int64_t largest_scratch_bytes =
      std::max<int64_t>(
          candidate_capacity,
          static_cast<int64_t>(std::max(num_classes, op_data->max_detections)) *
              num_boxes) *
      static_cast<int64_t>(sizeof(float));
  ANET_RUNTIME_ENSURE(
      context, largest_scratch_bytes <= std::numeric_limits<int32_t>::max());
  const int output_tensors[] = {
      kOutputTensorDetectionBoxes, kOutputTensorDetectionClasses,
      kOutputTensorDetectionScores, kOutputTensorNumDetections};
  const int64_t needed_output_elements[] = {
      detection_count * kNumCoordBox, detection_count, detection_count, 1};
  for (int i = 0; i < 4; ++i) {
    AnetRuntimeTensor* output =
        micro_context->AllocateTempOutputTensor(node, output_tensors[i]);
    ANET_RUNTIME_ENSURE(context, output != nullptr);
    ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, kAnetRuntimeFloat32);
    ANET_RUNTIME_ENSURE(context,
                        NumElements(output) >= needed_output_elements[i]);
    micro_context->DeallocateTempAnetRuntimeTensor(output);
  }

  op_data->input_box_encodings.scale = input_box_encodings->params.scale;
  op_data->input_box_encodings.zero_point =
      input_box_encodings->params.zero_point;
  op_data->input_class_predictions.scale =
      input_class_predictions->params.scale;
  op_data->input_class_predictions.zero_point =
      input_class_predictions->params.zero_point;
  op_data->input_anchors.scale = input_anchors->params.scale;
  op_data->input_anchors.zero_point = input_anchors->params.zero_point;

  // Scratch tensors
  ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
      context, num_boxes, &op_data->active_candidate_idx));
  ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
      context, num_boxes * kNumCoordBox * sizeof(float),
      &op_data->decoded_boxes_idx));
  ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
      context,
      input_class_predictions->dims->data[1] *
          input_class_predictions->dims->data[2] * sizeof(float),
      &op_data->scores_idx));

  // Additional buffers
  ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
      context, num_boxes * sizeof(float), &op_data->score_buffer_idx));
  ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
      context, num_boxes * sizeof(float), &op_data->keep_scores_idx));
  ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
      context, candidate_capacity * sizeof(float),
      &op_data->scores_after_regular_non_max_suppression_idx));
  ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
      context, candidate_capacity * sizeof(float),
      &op_data->sorted_values_idx));
  ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
      context, num_boxes * sizeof(int), &op_data->keep_indices_idx));
  // Regular suppression sorts up to candidate_capacity indices here, one more
  // than max_detections * num_boxes when either is 1.
  ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
      context, candidate_capacity * sizeof(int), &op_data->sorted_indices_idx));
  int buffer_size = std::max(num_classes, op_data->max_detections);
  ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
      context,
      std::max<int64_t>(static_cast<int64_t>(buffer_size) * num_boxes,
                        candidate_capacity) *
          sizeof(int),
      &op_data->buffer_idx));
  buffer_size = std::min(num_boxes, op_data->max_detections);
  ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
      context, buffer_size * num_boxes * sizeof(int), &op_data->selected_idx));

  // Outputs: detection_boxes, detection_scores, detection_classes,
  // num_detections
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 4);

  micro_context->DeallocateTempAnetRuntimeTensor(input_box_encodings);
  micro_context->DeallocateTempAnetRuntimeTensor(input_class_predictions);
  micro_context->DeallocateTempAnetRuntimeTensor(input_anchors);

  return kAnetRuntimeOk;
}

class Dequantizer {
 public:
  Dequantizer(int zero_point, float scale)
      : zero_point_(zero_point), scale_(scale) {}
  float operator()(uint8_t x) {
    return (static_cast<float>(x) - zero_point_) * scale_;
  }

 private:
  int zero_point_;
  float scale_;
};

template <class T>
T ReInterpretTensor(const AnetRuntimeEvalTensor* tensor) {
  const float* tensor_base = anet_runtime::micro::GetTensorData<float>(tensor);
  return reinterpret_cast<T>(tensor_base);
}

template <class T>
T ReInterpretTensor(AnetRuntimeEvalTensor* tensor) {
  float* tensor_base = anet_runtime::micro::GetTensorData<float>(tensor);
  return reinterpret_cast<T>(tensor_base);
}

AnetRuntimeStatus DecodeCenterSizeBoxes(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                   OpData* op_data) {
  // Parse input tensor boxencodings
  const AnetRuntimeEvalTensor* input_box_encodings =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensorBoxEncodings);
  ANET_RUNTIME_ENSURE_EQ(context, input_box_encodings->dims->data[0], kBatchSize);
  const int num_boxes = input_box_encodings->dims->data[1];
  ANET_RUNTIME_ENSURE(context, input_box_encodings->dims->data[2] >= kNumCoordBox);
  const AnetRuntimeEvalTensor* input_anchors =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensorAnchors);

  // Decode the boxes to get (ymin, xmin, ymax, xmax) based on the anchors
  CenterSizeEncoding box_centersize;
  CenterSizeEncoding scale_values = op_data->scale_values;
  CenterSizeEncoding anchor;
  for (int idx = 0; idx < num_boxes; ++idx) {
    switch (input_box_encodings->type) {
        // Float
      case kAnetRuntimeFloat32: {
        // Please see DequantizeBoxEncodings function for the support detail.
        const int box_encoding_idx = idx * input_box_encodings->dims->data[2];
        const float* boxes = &(anet_runtime::micro::GetTensorData<float>(
            input_box_encodings)[box_encoding_idx]);
        box_centersize = *reinterpret_cast<const CenterSizeEncoding*>(boxes);
        anchor =
            ReInterpretTensor<const CenterSizeEncoding*>(input_anchors)[idx];
        break;
      }
      default:
        // Unsupported type.
        return kAnetRuntimeError;
    }

    float ycenter = static_cast<float>(static_cast<double>(box_centersize.y) /
                                           static_cast<double>(scale_values.y) *
                                           static_cast<double>(anchor.h) +
                                       static_cast<double>(anchor.y));

    float xcenter = static_cast<float>(static_cast<double>(box_centersize.x) /
                                           static_cast<double>(scale_values.x) *
                                           static_cast<double>(anchor.w) +
                                       static_cast<double>(anchor.x));

    float half_h =
        static_cast<float>(0.5 *
                           (std::exp(static_cast<double>(box_centersize.h) /
                                     static_cast<double>(scale_values.h))) *
                           static_cast<double>(anchor.h));
    float half_w =
        static_cast<float>(0.5 *
                           (std::exp(static_cast<double>(box_centersize.w) /
                                     static_cast<double>(scale_values.w))) *
                           static_cast<double>(anchor.w));

    float* decoded_boxes = reinterpret_cast<float*>(
        context->GetScratchBuffer(context, op_data->decoded_boxes_idx));
    auto& box = reinterpret_cast<BoxCornerEncoding*>(decoded_boxes)[idx];
    box.ymin = ycenter - half_h;
    box.xmin = xcenter - half_w;
    box.ymax = ycenter + half_h;
    box.xmax = xcenter + half_w;
  }
  return kAnetRuntimeOk;
}

// Orders scores from high to low with NaN below every number, which keeps the
// strict weak ordering the sorts require (specs/0076, FUP-5); for two numbers it is
// exactly left > right, so every result for finite scores is unchanged.
bool ScoreIsHigher(float left, float right) {
  return left > right || (std::isnan(right) && !std::isnan(left));
}

void DecreasingPartialArgSort(const float* values, int num_values,
                              int num_to_sort, int* indices) {
  std::iota(indices, indices + num_values, 0);
  std::partial_sort(indices, indices + num_to_sort, indices + num_values,
                    [&values](const int i, const int j) {
                      if (ScoreIsHigher(values[i], values[j])) {
                        return true;
                      }
                      if (ScoreIsHigher(values[j], values[i])) {
                        return false;
                      }
                      return i < j;
                    });
}

template <typename Compare>
void InsertionSort(int* start, int* end, Compare compare) {
  for (int* i = start; i != end; ++i) {
    std::rotate(std::upper_bound(start, i, *i, compare), i, i + 1);
  }
}

template <typename Compare>
void TopDownMerge(int* values, int* scratch, const int half_num_values,
                  int num_values, Compare compare) {
  int left = 0;
  int right = half_num_values;

  for (int i = 0; i < num_values; i++) {
    if (left >= half_num_values ||
        (right < num_values && compare(values[right], values[left]))) {
      scratch[i] = values[right++];
    } else {
      scratch[i] = values[left++];
    }
  }
  anet_runtime::micro::CopyBytes(values, scratch, num_values * sizeof(int));
}

template <typename Compare>
void MergeSort(int* values, int* scratch, const int num_values,
               Compare compare) {
  constexpr int threshold = 20;

  if (num_values < threshold) {
    InsertionSort(values, values + num_values, compare);
    return;
  }

  const int half_num_values = num_values / 2;

  MergeSort(values, scratch, half_num_values, compare);
  MergeSort(values + half_num_values, scratch, num_values - half_num_values,
            compare);
  TopDownMerge(values, scratch, half_num_values, num_values, compare);
}

void DecreasingArgSort(const float* values, int num_values, int* indices,
                       int* scratch) {
  std::iota(indices, indices + num_values, 0);

  MergeSort(indices, scratch, num_values, [&values](const int i, const int j) {
    return ScoreIsHigher(values[i], values[j]);
  });
}

int SelectDetectionsAboveScoreThreshold(const float* values, int size,
                                        const float threshold,
                                        float* keep_values, int* keep_indices) {
  int counter = 0;
  for (int i = 0; i < size; i++) {
    if (values[i] >= threshold) {
      keep_values[counter] = values[i];
      keep_indices[counter] = i;
      counter++;
    }
  }
  return counter;
}

bool ValidateBoxes(const float* decoded_boxes, const int num_boxes) {
  for (int i = 0; i < num_boxes; ++i) {
    // ymax>=ymin, xmax>=xmin
    auto& box = reinterpret_cast<const BoxCornerEncoding*>(decoded_boxes)[i];
    if (box.ymin >= box.ymax || box.xmin >= box.xmax) {
      return false;
    }
  }
  return true;
}

float ComputeIntersectionOverUnion(const float* decoded_boxes, const int i,
                                   const int j) {
  auto& box_i = reinterpret_cast<const BoxCornerEncoding*>(decoded_boxes)[i];
  auto& box_j = reinterpret_cast<const BoxCornerEncoding*>(decoded_boxes)[j];
  const float area_i = (box_i.ymax - box_i.ymin) * (box_i.xmax - box_i.xmin);
  const float area_j = (box_j.ymax - box_j.ymin) * (box_j.xmax - box_j.xmin);
  if (area_i <= 0 || area_j <= 0) return 0.0;
  const float intersection_ymin = std::max<float>(box_i.ymin, box_j.ymin);
  const float intersection_xmin = std::max<float>(box_i.xmin, box_j.xmin);
  const float intersection_ymax = std::min<float>(box_i.ymax, box_j.ymax);
  const float intersection_xmax = std::min<float>(box_i.xmax, box_j.xmax);
  const float intersection_area =
      std::max<float>(intersection_ymax - intersection_ymin, 0.0) *
      std::max<float>(intersection_xmax - intersection_xmin, 0.0);
  return intersection_area / (area_i + area_j - intersection_area);
}

// NonMaxSuppressionSingleClass() prunes out the box locations with high overlap
// before selecting the highest scoring boxes (max_detections in number)
// It assumes all boxes are good in beginning and sorts based on the scores.
// If lower-scoring box has too much overlap with a higher-scoring box,
// we get rid of the lower-scoring box.
// Complexity is O(N^2) pairwise comparison between boxes
AnetRuntimeStatus NonMaxSuppressionSingleClassHelper(
    AnetRuntimeContext* context, AnetRuntimeNode* node, OpData* op_data,
    const float* scores, int* selected, int* selected_size,
    int max_detections) {
  const AnetRuntimeEvalTensor* input_box_encodings =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensorBoxEncodings);
  const int num_boxes = input_box_encodings->dims->data[1];
  const float non_max_suppression_score_threshold =
      op_data->non_max_suppression_score_threshold;
  const float intersection_over_union_threshold =
      op_data->intersection_over_union_threshold;
  // Maximum detections should be positive.
  ANET_RUNTIME_ENSURE(context, (max_detections >= 0));
  // intersection_over_union_threshold should be positive
  // and should be less than 1.
  ANET_RUNTIME_ENSURE(context, (intersection_over_union_threshold > 0.0f) &&
                              (intersection_over_union_threshold <= 1.0f));
  // Validate boxes
  float* decoded_boxes = reinterpret_cast<float*>(
      context->GetScratchBuffer(context, op_data->decoded_boxes_idx));

  ANET_RUNTIME_ENSURE(context, ValidateBoxes(decoded_boxes, num_boxes));

  // threshold scores
  int* keep_indices = reinterpret_cast<int*>(
      context->GetScratchBuffer(context, op_data->keep_indices_idx));
  float* keep_scores = reinterpret_cast<float*>(
      context->GetScratchBuffer(context, op_data->keep_scores_idx));
  int num_scores_kept = SelectDetectionsAboveScoreThreshold(
      scores, num_boxes, non_max_suppression_score_threshold, keep_scores,
      keep_indices);
  int* sorted_indices = reinterpret_cast<int*>(
      context->GetScratchBuffer(context, op_data->sorted_indices_idx));

  // Reusing keep_indices for scratch buffer and write back its values
  // after the sorting is done.
  DecreasingArgSort(keep_scores, num_scores_kept, sorted_indices, keep_indices);
  int counter = 0;
  for (int i = 0; i < num_boxes; i++) {
    if (scores[i] >= non_max_suppression_score_threshold) {
      keep_indices[counter] = i;
      counter++;
    }
  }

  const int num_boxes_kept = num_scores_kept;
  const int output_size = std::min(num_boxes_kept, max_detections);
  *selected_size = 0;

  int num_active_candidate = num_boxes_kept;
  uint8_t* active_box_candidate = reinterpret_cast<uint8_t*>(
      context->GetScratchBuffer(context, op_data->active_candidate_idx));

  for (int row = 0; row < num_boxes_kept; row++) {
    active_box_candidate[row] = 1;
  }
  for (int i = 0; i < num_boxes_kept; ++i) {
    if (num_active_candidate == 0 || *selected_size >= output_size) break;
    if (active_box_candidate[i] == 1) {
      selected[(*selected_size)++] = keep_indices[sorted_indices[i]];
      active_box_candidate[i] = 0;
      num_active_candidate--;
    } else {
      continue;
    }
    for (int j = i + 1; j < num_boxes_kept; ++j) {
      if (active_box_candidate[j] == 1) {
        float intersection_over_union = ComputeIntersectionOverUnion(
            decoded_boxes, keep_indices[sorted_indices[i]],
            keep_indices[sorted_indices[j]]);

        if (intersection_over_union > intersection_over_union_threshold) {
          active_box_candidate[j] = 0;
          num_active_candidate--;
        }
      }
    }
  }

  return kAnetRuntimeOk;
}

// This function implements a regular version of Non Maximal Suppression (NMS)
// for multiple classes where
// 1) we do NMS separately for each class across all anchors and
// 2) keep only the highest anchor scores across all classes
// 3) The worst runtime of the regular NMS is O(K*N^2)
// where N is the number of anchors and K the number of
// classes.
AnetRuntimeStatus NonMaxSuppressionMultiClassRegularHelper(AnetRuntimeContext* context,
                                                      AnetRuntimeNode* node,
                                                      OpData* op_data,
                                                      const float* scores) {
  const AnetRuntimeEvalTensor* input_box_encodings =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensorBoxEncodings);
  const AnetRuntimeEvalTensor* input_class_predictions =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensorClassPredictions);
  AnetRuntimeEvalTensor* detection_boxes =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensorDetectionBoxes);
  AnetRuntimeEvalTensor* detection_classes = anet_runtime::micro::GetEvalOutput(
      context, node, kOutputTensorDetectionClasses);
  AnetRuntimeEvalTensor* detection_scores =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensorDetectionScores);
  AnetRuntimeEvalTensor* num_detections =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensorNumDetections);

  const int num_boxes = input_box_encodings->dims->data[1];
  const int num_classes = op_data->num_classes;
  const int num_detections_per_class = op_data->detections_per_class;
  const int max_detections = op_data->max_detections;
  const int num_classes_with_background =
      input_class_predictions->dims->data[2];
  // The row index offset is 1 if background class is included and 0 otherwise.
  int label_offset = num_classes_with_background - num_classes;
  ANET_RUNTIME_ENSURE(context, num_detections_per_class > 0);

  // For each class, perform non-max suppression.
  float* class_scores = reinterpret_cast<float*>(
      context->GetScratchBuffer(context, op_data->score_buffer_idx));
  int* box_indices_after_regular_non_max_suppression = reinterpret_cast<int*>(
      context->GetScratchBuffer(context, op_data->buffer_idx));
  float* scores_after_regular_non_max_suppression =
      reinterpret_cast<float*>(context->GetScratchBuffer(
          context, op_data->scores_after_regular_non_max_suppression_idx));

  int size_of_sorted_indices = 0;
  int* sorted_indices = reinterpret_cast<int*>(
      context->GetScratchBuffer(context, op_data->sorted_indices_idx));
  float* sorted_values = reinterpret_cast<float*>(
      context->GetScratchBuffer(context, op_data->sorted_values_idx));

  for (int col = 0; col < num_classes; col++) {
    for (int row = 0; row < num_boxes; row++) {
      // Get scores of boxes corresponding to all anchors for single class
      class_scores[row] =
          *(scores + row * num_classes_with_background + col + label_offset);
    }
    // Perform non-maximal suppression on single class
    int selected_size = 0;
    int* selected = reinterpret_cast<int*>(
        context->GetScratchBuffer(context, op_data->selected_idx));
    ANET_RUNTIME_ENSURE_STATUS(NonMaxSuppressionSingleClassHelper(
        context, node, op_data, class_scores, selected, &selected_size,
        num_detections_per_class));
    // Add selected indices from non-max suppression of boxes in this class
    int output_index = size_of_sorted_indices;
    for (int i = 0; i < selected_size; i++) {
      int selected_index = selected[i];

      box_indices_after_regular_non_max_suppression[output_index] =
          (selected_index * num_classes_with_background + col + label_offset);
      scores_after_regular_non_max_suppression[output_index] =
          class_scores[selected_index];
      output_index++;
    }
    // Sort the max scores among the selected indices
    // Get the indices for top scores
    int num_indices_to_sort = std::min(output_index, max_detections);
    DecreasingPartialArgSort(scores_after_regular_non_max_suppression,
                             output_index, num_indices_to_sort, sorted_indices);

    // Copy values to temporary vectors
    for (int row = 0; row < num_indices_to_sort; row++) {
      int temp = sorted_indices[row];
      sorted_indices[row] = box_indices_after_regular_non_max_suppression[temp];
      sorted_values[row] = scores_after_regular_non_max_suppression[temp];
    }
    // Copy scores and indices from temporary vectors
    for (int row = 0; row < num_indices_to_sort; row++) {
      box_indices_after_regular_non_max_suppression[row] = sorted_indices[row];
      scores_after_regular_non_max_suppression[row] = sorted_values[row];
    }
    size_of_sorted_indices = num_indices_to_sort;
  }

  // Allocate output tensors
  for (int output_box_index = 0; output_box_index < max_detections;
       output_box_index++) {
    if (output_box_index < size_of_sorted_indices) {
      const int anchor_index = floor(
          box_indices_after_regular_non_max_suppression[output_box_index] /
          num_classes_with_background);
      const int class_index =
          box_indices_after_regular_non_max_suppression[output_box_index] -
          anchor_index * num_classes_with_background - label_offset;
      const float selected_score =
          scores_after_regular_non_max_suppression[output_box_index];
      // detection_boxes
      float* decoded_boxes = reinterpret_cast<float*>(
          context->GetScratchBuffer(context, op_data->decoded_boxes_idx));
      ReInterpretTensor<BoxCornerEncoding*>(detection_boxes)[output_box_index] =
          reinterpret_cast<BoxCornerEncoding*>(decoded_boxes)[anchor_index];
      // detection_classes
      anet_runtime::micro::GetTensorData<float>(detection_classes)[output_box_index] =
          class_index;
      // detection_scores
      anet_runtime::micro::GetTensorData<float>(detection_scores)[output_box_index] =
          selected_score;
    } else {
      ReInterpretTensor<BoxCornerEncoding*>(
          detection_boxes)[output_box_index] = {0.0f, 0.0f, 0.0f, 0.0f};
      // detection_classes
      anet_runtime::micro::GetTensorData<float>(detection_classes)[output_box_index] =
          0.0f;
      // detection_scores
      anet_runtime::micro::GetTensorData<float>(detection_scores)[output_box_index] =
          0.0f;
    }
  }
  anet_runtime::micro::GetTensorData<float>(num_detections)[0] =
      size_of_sorted_indices;

  return kAnetRuntimeOk;
}

// This function implements a fast version of Non Maximal Suppression for
// multiple classes where
// 1) we keep the top-k scores for each anchor and
// 2) during NMS, each anchor only uses the highest class score for sorting.
// 3) Compared to standard NMS, the worst runtime of this version is O(N^2)
// instead of O(KN^2) where N is the number of anchors and K the number of
// classes.
AnetRuntimeStatus NonMaxSuppressionMultiClassFastHelper(AnetRuntimeContext* context,
                                                   AnetRuntimeNode* node,
                                                   OpData* op_data,
                                                   const float* scores) {
  const AnetRuntimeEvalTensor* input_box_encodings =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensorBoxEncodings);
  const AnetRuntimeEvalTensor* input_class_predictions =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensorClassPredictions);
  AnetRuntimeEvalTensor* detection_boxes =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensorDetectionBoxes);

  AnetRuntimeEvalTensor* detection_classes = anet_runtime::micro::GetEvalOutput(
      context, node, kOutputTensorDetectionClasses);
  AnetRuntimeEvalTensor* detection_scores =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensorDetectionScores);
  AnetRuntimeEvalTensor* num_detections =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensorNumDetections);

  const int num_boxes = input_box_encodings->dims->data[1];
  const int num_classes = op_data->num_classes;
  const int max_categories_per_anchor = op_data->max_classes_per_detection;
  const int num_classes_with_background =
      input_class_predictions->dims->data[2];

  // The row index offset is 1 if background class is included and 0 otherwise.
  int label_offset = num_classes_with_background - num_classes;
  ANET_RUNTIME_ENSURE(context, (max_categories_per_anchor > 0));
  const int num_categories_per_anchor =
      std::min(max_categories_per_anchor, num_classes);
  float* max_scores = reinterpret_cast<float*>(
      context->GetScratchBuffer(context, op_data->score_buffer_idx));
  int* sorted_class_indices = reinterpret_cast<int*>(
      context->GetScratchBuffer(context, op_data->buffer_idx));

  for (int row = 0; row < num_boxes; row++) {
    const float* box_scores =
        scores + row * num_classes_with_background + label_offset;
    int* class_indices = sorted_class_indices + row * num_classes;
    DecreasingPartialArgSort(box_scores, num_classes, num_categories_per_anchor,
                             class_indices);
    max_scores[row] = box_scores[class_indices[0]];
  }

  // Perform non-maximal suppression on max scores
  int selected_size = 0;
  int* selected = reinterpret_cast<int*>(
      context->GetScratchBuffer(context, op_data->selected_idx));
  ANET_RUNTIME_ENSURE_STATUS(NonMaxSuppressionSingleClassHelper(
      context, node, op_data, max_scores, selected, &selected_size,
      op_data->max_detections));

  // Allocate output tensors
  int output_box_index = 0;

  for (int i = 0; i < selected_size; i++) {
    int selected_index = selected[i];

    const float* box_scores =
        scores + selected_index * num_classes_with_background + label_offset;
    const int* class_indices =
        sorted_class_indices + selected_index * num_classes;

    // Each selected anchor fills one row of num_categories_per_anchor entries,
    // the layout prepare sized the outputs for; counting entries instead of
    // anchors here wrote past the outputs whenever an anchor kept two or more
    // classes (specs/0076).
    for (int col = 0; col < num_categories_per_anchor; ++col) {
      int box_offset = num_categories_per_anchor * output_box_index + col;

      // detection_boxes
      float* decoded_boxes = reinterpret_cast<float*>(
          context->GetScratchBuffer(context, op_data->decoded_boxes_idx));
      ReInterpretTensor<BoxCornerEncoding*>(detection_boxes)[box_offset] =
          reinterpret_cast<BoxCornerEncoding*>(decoded_boxes)[selected_index];

      // detection_classes
      anet_runtime::micro::GetTensorData<float>(detection_classes)[box_offset] =
          class_indices[col];

      // detection_scores
      anet_runtime::micro::GetTensorData<float>(detection_scores)[box_offset] =
          box_scores[class_indices[col]];
    }
    output_box_index++;
  }

  anet_runtime::micro::GetTensorData<float>(num_detections)[0] = output_box_index;
  return kAnetRuntimeOk;
}

AnetRuntimeStatus NonMaxSuppressionMultiClass(AnetRuntimeContext* context,
                                         AnetRuntimeNode* node, OpData* op_data) {
  // Get the input tensors
  const AnetRuntimeEvalTensor* input_box_encodings =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensorBoxEncodings);
  const AnetRuntimeEvalTensor* input_class_predictions =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensorClassPredictions);
  const int num_boxes = input_box_encodings->dims->data[1];
  const int num_classes = op_data->num_classes;

  ANET_RUNTIME_ENSURE_EQ(context, input_class_predictions->dims->data[0],
                    kBatchSize);
  ANET_RUNTIME_ENSURE_EQ(context, input_class_predictions->dims->data[1], num_boxes);
  const int num_classes_with_background =
      input_class_predictions->dims->data[2];

  ANET_RUNTIME_ENSURE(context, (num_classes_with_background - num_classes <= 1));
  ANET_RUNTIME_ENSURE(context, (num_classes_with_background >= num_classes));

  const float* scores;
  switch (input_class_predictions->type) {
    case kAnetRuntimeFloat32:
      scores = anet_runtime::micro::GetTensorData<float>(input_class_predictions);
      break;
    default:
      // Unsupported type.
      return kAnetRuntimeError;
  }

  if (op_data->use_regular_non_max_suppression) {
    ANET_RUNTIME_ENSURE_STATUS(NonMaxSuppressionMultiClassRegularHelper(
        context, node, op_data, scores));
  } else {
    ANET_RUNTIME_ENSURE_STATUS(
        NonMaxSuppressionMultiClassFastHelper(context, node, op_data, scores));
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus DetectionPostProcessEval(AnetRuntimeContext* context,
                                      AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE(context, (kBatchSize == 1));
  auto* op_data = static_cast<OpData*>(node->user_data);

  // These two functions correspond to two blocks in the Object Detection model.
  // In future, we would like to break the custom op in two blocks, which is
  // currently not feasible because we would like to input quantized inputs
  // and do all calculations in float. Mixed quantized/float calculations are
  // currently not supported in Antinet runtime.

  // This fills in temporary decoded_boxes
  // by transforming input_box_encodings and input_anchors from
  // CenterSizeEncodings to BoxCornerEncoding
  ANET_RUNTIME_ENSURE_STATUS(DecodeCenterSizeBoxes(context, node, op_data));

  // This fills in the output tensors
  // by choosing effective set of decoded boxes
  // based on Non Maximal Suppression, i.e. selecting
  // highest scoring non-overlapping boxes.
  ANET_RUNTIME_ENSURE_STATUS(NonMaxSuppressionMultiClass(context, node, op_data));

  return kAnetRuntimeOk;
}
}  // namespace

ANET_MICRO_RUNTIMERegistration* Register_DETECTION_POSTPROCESS() {
  static ANET_MICRO_RUNTIMERegistration r = anet_runtime::micro::RegisterOp(
      DetectionPostProcessInit, DetectionPostProcessPrepare,
      DetectionPostProcessEval);
  return &r;
}

}  // namespace micro
}  // namespace anet_runtime
