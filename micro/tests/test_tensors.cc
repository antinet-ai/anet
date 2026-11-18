#include "check.h"
#include "fixtures.h"
#include "test_list.h"

namespace anet_micro_test {
namespace {

constexpr size_t kCategoryCount = 2;
constexpr size_t kNoPersonIndex = 0;
constexpr size_t kPersonIndex = 1;

// The scores the host's reference kernels give for the two test images, recorded on
// 2026-11-18. Optimised kernels may round differently by one step.
constexpr int kReferencePersonScores[2][kCategoryCount] = {{-113, 113},
                                                            {57, -57}};
constexpr int kAllowedStepDifference = 1;

bool WithinOneStep(int actual, int reference) {
  const int difference = actual > reference ? actual - reference : reference - actual;
  return difference <= kAllowedStepDifference;
}

int8_t image_pixels[kImageSide * kImageSide];

}  // namespace

void TensorInformationDescribesTheModel() {
  anet_micro_model* model = nullptr;
  ANET_CHECK(LoadModel(anet_test_person_model, anet_test_person_model_size, &model, nullptr) ==
             ANET_MICRO_OK);
  size_t input_count = 0;
  size_t output_count = 0;
  ANET_CHECK(anet_micro_input_count(model, &input_count) == ANET_MICRO_OK && input_count == 1);
  ANET_CHECK(anet_micro_output_count(model, &output_count) == ANET_MICRO_OK && output_count == 1);
  anet_micro_tensor_info input;
  ANET_CHECK(anet_micro_input_info(model, 0, &input) == ANET_MICRO_OK);
  ANET_CHECK(input.type == ANET_MICRO_TYPE_INT8);
  ANET_CHECK(input.dimension_count == 4);
  ANET_CHECK(input.dimensions[1] == 96 && input.dimensions[2] == 96 && input.dimensions[3] == 1);
  ANET_CHECK(input.byte_size == kImageSide * kImageSide);
  ANET_CHECK(input.scale > 0.0f);
  anet_micro_tensor_info output;
  ANET_CHECK(anet_micro_output_info(model, 0, &output) == ANET_MICRO_OK);
  ANET_CHECK(output.type == ANET_MICRO_TYPE_INT8 && output.byte_size == kCategoryCount);
  ANET_CHECK(anet_micro_input_info(model, 1, &input) == ANET_MICRO_ERROR_TENSOR_MISMATCH);
  ANET_CHECK(anet_micro_unload(model) == ANET_MICRO_OK);
}

void MismatchedTensorAccessIsRefused() {
  anet_micro_model* model = nullptr;
  ANET_CHECK(LoadModel(anet_test_person_model, anet_test_person_model_size, &model, nullptr) ==
             ANET_MICRO_OK);
  int8_t pixels[kImageSide * kImageSide] = {};
  ANET_CHECK(anet_micro_write_input(model, 0, ANET_MICRO_TYPE_UINT8, pixels, sizeof(pixels)) ==
             ANET_MICRO_ERROR_TENSOR_MISMATCH);
  ANET_CHECK(anet_micro_write_input(model, 0, ANET_MICRO_TYPE_INT8, pixels, sizeof(pixels) - 1) ==
             ANET_MICRO_ERROR_TENSOR_MISMATCH);
  ANET_CHECK(anet_micro_write_input(model, 1, ANET_MICRO_TYPE_INT8, pixels, sizeof(pixels)) ==
             ANET_MICRO_ERROR_TENSOR_MISMATCH);
  ANET_CHECK(anet_micro_write_input(model, 0, ANET_MICRO_TYPE_INT8, nullptr, sizeof(pixels)) ==
             ANET_MICRO_ERROR_ARGUMENT);
  int8_t scores[kCategoryCount];
  ANET_CHECK(anet_micro_read_output(model, 0, ANET_MICRO_TYPE_FLOAT32, scores, sizeof(scores)) ==
             ANET_MICRO_ERROR_TENSOR_MISMATCH);
  ANET_CHECK(anet_micro_read_output(model, 0, ANET_MICRO_TYPE_INT8, scores, sizeof(scores) + 1) ==
             ANET_MICRO_ERROR_TENSOR_MISMATCH);
  ANET_CHECK(anet_micro_read_output(model, 3, ANET_MICRO_TYPE_INT8, scores, sizeof(scores)) ==
             ANET_MICRO_ERROR_TENSOR_MISMATCH);
  ANET_CHECK(anet_micro_invoke(model, nullptr) == ANET_MICRO_ERROR_ARGUMENT);
  ANET_CHECK(anet_micro_unload(model) == ANET_MICRO_OK);
}

void PersonDetectionGivesTheReferenceScores() {
  anet_micro_model* model = nullptr;
  ANET_CHECK(LoadModel(anet_test_person_model, anet_test_person_model_size, &model, nullptr) ==
             ANET_MICRO_OK);
  anet_micro_digest loaded_digest;
  ANET_CHECK(anet_micro_model_digest(model, &loaded_digest) == ANET_MICRO_OK);

  const uint8_t* images[2] = {anet_test_person_image, anet_test_no_person_image};
  const size_t image_sizes[2] = {anet_test_person_image_size, anet_test_no_person_image_size};
  for (size_t image = 0; image < 2; ++image) {
    ANET_CHECK(DecodeTestImage(images[image], image_sizes[image], image_pixels));
    ANET_CHECK(anet_micro_write_input(model, 0, ANET_MICRO_TYPE_INT8, image_pixels,
                                      sizeof(image_pixels)) == ANET_MICRO_OK);
    anet_micro_digest invoked_digest;
    ANET_CHECK(anet_micro_invoke(model, &invoked_digest) == ANET_MICRO_OK);
    ANET_CHECK(BytesEqual(invoked_digest.bytes, loaded_digest.bytes, ANET_MICRO_DIGEST_BYTES));
    int8_t scores[kCategoryCount];
    ANET_CHECK(anet_micro_read_output(model, 0, ANET_MICRO_TYPE_INT8, scores, sizeof(scores)) ==
               ANET_MICRO_OK);
    Print("    image %u: no person %d, person %d\n", static_cast<unsigned int>(image),
          scores[kNoPersonIndex], scores[kPersonIndex]);
    const bool person_expected = image == 0;
    ANET_CHECK(person_expected ? scores[kPersonIndex] > scores[kNoPersonIndex]
                               : scores[kNoPersonIndex] > scores[kPersonIndex]);
    ANET_CHECK(WithinOneStep(scores[kNoPersonIndex], kReferencePersonScores[image][kNoPersonIndex]));
    ANET_CHECK(WithinOneStep(scores[kPersonIndex], kReferencePersonScores[image][kPersonIndex]));
  }
  ANET_CHECK(anet_micro_unload(model) == ANET_MICRO_OK);
}

}  // namespace anet_micro_test
