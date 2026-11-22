// specs/0074 ETU-5: a Vela-compiled model runs its NPU part on the Ethos-U and answers what the
// source model answers on the CPU kernels of the same image, within one quantization step.
#include <cstring>

#include "check.h"
#include "fixtures.h"
#include "anet_runtime/micro/schema/schema_generated.h"
#include "test_list.h"

extern const uint8_t anet_test_person_npu_model[];
extern const size_t anet_test_person_npu_model_size;

namespace anet_micro_test {
namespace {

constexpr size_t kCategoryCount = 2;
constexpr int kAllowedStepDifference = 1;
constexpr char kNpuOperatorName[] = "ethos-u";

int8_t image_pixels[kImageSide * kImageSide];

// A model with no NPU operator would run wholly on the CPU and pass as an NPU run, so the compiled
// model must hold at least one.
bool HasNpuOperator(const uint8_t* model_bytes) {
  const auto* model = anet_runtime::GetModel(model_bytes);
  const auto* codes = model->operator_codes();
  if (codes == nullptr) {
    return false;
  }
  for (const auto* code : *codes) {
    if (code->custom_code() != nullptr && std::strcmp(code->custom_code()->c_str(), kNpuOperatorName) == 0) {
      return true;
    }
  }
  return false;
}

// Runs the model on both test images and writes its two scores per image.
bool ScoresOfBothImages(const uint8_t* model_bytes, size_t model_size, int8_t scores[2][kCategoryCount]) {
  anet_micro_model* model = nullptr;
  anet_micro_failure failure;
  if (LoadModel(model_bytes, model_size, &model, &failure) != ANET_MICRO_OK) {
    Print("    load failed, %u arena bytes missing\n", static_cast<unsigned int>(failure.missing_arena_bytes));
    return false;
  }
  const uint8_t* images[2] = {anet_test_person_image, anet_test_no_person_image};
  const size_t image_sizes[2] = {anet_test_person_image_size, anet_test_no_person_image_size};
  bool succeeded = true;
  for (size_t image = 0; image < 2 && succeeded; ++image) {
    anet_micro_digest digest;
    succeeded = DecodeTestImage(images[image], image_sizes[image], image_pixels) &&
                anet_micro_write_input(model, 0, ANET_MICRO_TYPE_INT8, image_pixels, sizeof(image_pixels)) ==
                    ANET_MICRO_OK &&
                anet_micro_invoke(model, &digest) == ANET_MICRO_OK &&
                anet_micro_read_output(model, 0, ANET_MICRO_TYPE_INT8, scores[image], kCategoryCount) ==
                    ANET_MICRO_OK;
  }
  return anet_micro_unload(model) == ANET_MICRO_OK && succeeded;
}

}  // namespace

void TheNpuModelAnswersAsTheCpuModelDoes() {
  ANET_CHECK(HasNpuOperator(anet_test_person_npu_model));
  int8_t cpu_scores[2][kCategoryCount];
  int8_t npu_scores[2][kCategoryCount];
  ANET_CHECK(ScoresOfBothImages(anet_test_person_model, anet_test_person_model_size, cpu_scores));
  ANET_CHECK(ScoresOfBothImages(anet_test_person_npu_model, anet_test_person_npu_model_size, npu_scores));
  for (size_t image = 0; image < 2; ++image) {
    for (size_t category = 0; category < kCategoryCount; ++category) {
      const int difference = npu_scores[image][category] - cpu_scores[image][category];
      Print("    image %u category %u: cpu %d, npu %d\n", static_cast<unsigned int>(image),
            static_cast<unsigned int>(category), cpu_scores[image][category], npu_scores[image][category]);
      ANET_CHECK(difference <= kAllowedStepDifference && difference >= -kAllowedStepDifference);
    }
  }
}

}  // namespace anet_micro_test
