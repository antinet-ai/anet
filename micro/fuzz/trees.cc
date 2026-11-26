// libFuzzer entry point for micro tree files (specs/0112, ES3-16): arbitrary bytes are loaded as a
// file and, when they load, predicted with inputs that take every branch kind: zeros, missing
// values (NaN), negative and large numbers and whole-number categories.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "anet_micro_trees.h"

namespace {

constexpr size_t kLargestFile = 1 << 20;
// Inputs and outputs are sized from the header, which the file's size does not bound.
constexpr size_t kLargestRow = 1 << 16;

template <typename T>
void PredictEachPattern(const anet_micro_trees_model& model) {
  const size_t outputs = anet_micro_trees_output_count(&model);
  if (model.feature_count > kLargestRow || outputs > kLargestRow) {
    return;
  }
  const T patterns[] = {T(0), static_cast<T>(NAN), T(-1), T(3), T(1e30), T(0.5)};
  std::vector<T> input(model.feature_count);
  std::vector<T> output(outputs);
  std::vector<T> raw(outputs);
  for (T pattern : patterns) {
    for (size_t index = 0; index < input.size(); ++index) {
      input[index] = (index % 2 == 0) ? pattern : static_cast<T>(index);
    }
    anet_micro_trees_status status;
    if constexpr (sizeof(T) == sizeof(float)) {
      status = anet_micro_trees_predict_f32(&model, input.data(), input.size(), output.data(),
                                            output.size(), raw.data());
    } else {
      status = anet_micro_trees_predict_f64(&model, input.data(), input.size(), output.data(),
                                            output.size(), raw.data());
    }
    if (status != ANET_MICRO_TREES_OK) {
      __builtin_trap();
    }
  }
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size > kLargestFile) {
    return -1;
  }
  // The loader reads the file in place and needs it aligned to 8 bytes.
  std::vector<uint64_t> aligned((size + 7) / 8 + 1);
  std::memcpy(aligned.data(), data, size);
  anet_micro_trees_model model;
  const char* reason = nullptr;
  if (anet_micro_trees_load(reinterpret_cast<const uint8_t*>(aligned.data()), size, &model,
                            &reason) != ANET_MICRO_TREES_OK) {
    if (reason == nullptr) {
      __builtin_trap();
    }
    return 0;
  }
  if (model.element_bits == 32) {
    PredictEachPattern<float>(model);
  } else {
    PredictEachPattern<double>(model);
  }
  return 0;
}
