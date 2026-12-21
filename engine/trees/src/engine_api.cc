/*!
 * \file engine_api.cc
 * \brief The C functions the anet engine calls (specs/0081). Every C++ exception stops here and
 *        becomes an error message, since none may cross into the engine's Rust code.
 */
#include <anet_trees/engine_api.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include <anet_trees/enum/typeinfo.h>
#include <anet_trees/model_check.h>
#include <anet_trees/predictor.h>
#include <anet_trees/tree.h>

#include "./micro_tree_file.h"

struct AnetTreesEngineModel {
  std::unique_ptr<anet_trees::Model> model;
  AnetTreesEngineShape shape;
};

namespace {

void WriteError(char* error, size_t error_capacity, char const* message) {
  if (error == nullptr || error_capacity == 0) {
    return;
  }
  if (message == nullptr) {
    error[0] = '\0';
    return;
  }
  size_t const length = std::min(std::strlen(message), error_capacity - 1);
  std::memcpy(error, message, length);
  error[length] = '\0';
}

template <typename Body>
int Guarded(char* error, size_t error_capacity, Body body) {
  try {
    body();
    return 0;
  } catch (std::bad_alloc const&) {
    WriteError(error, error_capacity, "the tree model needs more memory than is available");
  } catch (std::exception const& exception) {
    WriteError(error, error_capacity, exception.what());
  } catch (...) {
    WriteError(error, error_capacity, "the tree library failed with an unknown error");
  }
  return 1;
}

template <typename ElementT>
int Predict(AnetTreesEngineModel const* model, ElementT const* input, uint64_t rows,
    ElementT* output, char* error, size_t error_capacity,
    anet_trees::predictor::PredictKind kind = anet_trees::predictor::PredictKind::kPredictDefault) {
  if (model == nullptr) {
    WriteError(error, error_capacity, "model pointer is null");
    return 1;
  }
  if (input == nullptr) {
    WriteError(error, error_capacity, "input pointer is null");
    return 1;
  }
  if (output == nullptr) {
    WriteError(error, error_capacity, "output pointer is null");
    return 1;
  }
  bool const wants_f64 = sizeof(ElementT) == sizeof(double);
  if (static_cast<bool>(model->shape.uses_f64) != wants_f64) {
    WriteError(error, error_capacity, "the input's element type differs from the model's");
    return 1;
  }
  return Guarded(error, error_capacity, [&] {
    anet_trees::predictor::Configuration configuration;
    configuration.nthread = 1;
    configuration.pred_kind = kind;
    anet_trees::predictor::Predict<ElementT>(*model->model, input, rows, output, configuration);
  });
}

}  // namespace

extern "C" int anet_trees_engine_load(uint8_t const* bytes, size_t size,
    AnetTreesEngineModel** model, char* error, size_t error_capacity) {
  if (model == nullptr) {
    WriteError(error, error_capacity, "model output pointer is null");
    return 1;
  }
  *model = nullptr;
  if (size > 0 && bytes == nullptr) {
    WriteError(error, error_capacity, "model bytes pointer is null");
    return 1;
  }
  return Guarded(error, error_capacity, [&] {
    auto loaded = std::make_unique<AnetTreesEngineModel>();
    loaded->model = anet_trees::Model::DeserializeFromBoundedBuffer(
        reinterpret_cast<char const*>(bytes), size);
    anet_trees::CheckModelForPrediction(*loaded->model);
    anet_trees::Model const& checked = *loaded->model;
    int32_t max_num_class = 0;
    for (int32_t target = 0; target < checked.num_target; ++target) {
      max_num_class = std::max(max_num_class, checked.num_class[target]);
    }
    loaded->shape = AnetTreesEngineShape{checked.num_feature, checked.num_target, max_num_class,
        static_cast<uint8_t>(checked.GetThresholdType() == anet_trees::TypeInfo::kFloat64),
        static_cast<uint64_t>(checked.GetNumTree())};
    *model = loaded.release();
  });
}

extern "C" void anet_trees_engine_shape(
    AnetTreesEngineModel const* model, AnetTreesEngineShape* shape) {
  if (model == nullptr || shape == nullptr) {
    return;
  }
  *shape = model->shape;
}

extern "C" int anet_trees_engine_predict_f32(AnetTreesEngineModel const* model,
    float const* input, uint64_t rows, float* output, char* error, size_t error_capacity) {
  return Predict(model, input, rows, output, error, error_capacity);
}

extern "C" int anet_trees_engine_predict_f64(AnetTreesEngineModel const* model,
    double const* input, uint64_t rows, double* output, char* error, size_t error_capacity) {
  return Predict(model, input, rows, output, error, error_capacity);
}

extern "C" int anet_trees_engine_predict_raw_f32(AnetTreesEngineModel const* model,
    float const* input, uint64_t rows, float* output, char* error, size_t error_capacity) {
  return Predict(model, input, rows, output, error, error_capacity,
      anet_trees::predictor::PredictKind::kPredictRaw);
}

extern "C" int anet_trees_engine_predict_raw_f64(AnetTreesEngineModel const* model,
    double const* input, uint64_t rows, double* output, char* error, size_t error_capacity) {
  return Predict(model, input, rows, output, error, error_capacity,
      anet_trees::predictor::PredictKind::kPredictRaw);
}

extern "C" int anet_trees_engine_micro_file(AnetTreesEngineModel const* model, uint8_t* buffer,
    size_t capacity, size_t* size, char* error, size_t error_capacity) {
  if (model == nullptr) {
    WriteError(error, error_capacity, "model pointer is null");
    return 1;
  }
  if (size == nullptr) {
    WriteError(error, error_capacity, "size output pointer is null");
    return 1;
  }
  return Guarded(error, error_capacity, [&] {
    std::vector<std::uint8_t> const file = anet_trees::WriteMicroTreeFile(*model->model);
    if (buffer != nullptr) {
      if (capacity < file.size()) {
        throw std::runtime_error("the buffer is smaller than the micro tree file");
      }
      std::memcpy(buffer, file.data(), file.size());
    }
    *size = file.size();
  });
}

extern "C" void anet_trees_engine_free(AnetTreesEngineModel* model) {
  delete model;
}
