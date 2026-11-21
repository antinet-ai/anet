/*!
 * Copyright (c) 2023 by Contributors
 * \file predictor.cc
 * \brief C API for functions for Predictor
 */

#include <cstddef>
#include <cstdint>
#include <memory>

#include <anet_trees/c_api.h>
#include <anet_trees/c_api_error.h>
#include <anet_trees/predictor.h>
#include <anet_trees/logging.h>

#include "./c_api_utils.h"

int AnetTreesPredictorParseConfig(char const* config_json, AnetTreesPredictorConfigHandle* out) {
  API_BEGIN();
  auto parsed_config = std::make_unique<anet_trees::predictor::Configuration>(config_json);
  *out = static_cast<AnetTreesPredictorConfigHandle>(parsed_config.release());
  API_END();
}

int AnetTreesPredictorDeleteConfig(AnetTreesPredictorConfigHandle handle) {
  API_BEGIN();
  delete static_cast<anet_trees::predictor::Configuration*>(handle);
  API_END();
}

int AnetTreesPredictorGetOutputShape(AnetTreesModelHandle model, std::uint64_t num_row,
    AnetTreesPredictorConfigHandle config, std::uint64_t const** out, std::uint64_t* out_ndim) {
  API_BEGIN();
  auto const* model_ = static_cast<anet_trees::Model const*>(model);
  auto const* config_ = static_cast<anet_trees::predictor::Configuration const*>(config);
  auto& shape = anet_trees::c_api::ReturnValueStore::Get()->ret_uint64_vec;
  shape = anet_trees::predictor::GetOutputShape(*model_, num_row, *config_);
  *out = shape.data();
  *out_ndim = shape.size();
  API_END();
}

int AnetTreesPredictorPredict(AnetTreesModelHandle model, void const* input, char const* input_type,
    std::uint64_t num_row, void* output, AnetTreesPredictorConfigHandle config) {
  API_BEGIN();
  auto const* model_ = static_cast<anet_trees::Model const*>(model);
  auto const* config_ = static_cast<anet_trees::predictor::Configuration const*>(config);
  std::string input_type_str = std::string(input_type);
  if (input_type_str == "float32") {
    anet_trees::predictor::Predict(
        *model_, static_cast<float const*>(input), num_row, static_cast<float*>(output), *config_);
  } else if (input_type_str == "float64") {
    anet_trees::predictor::Predict(*model_, static_cast<double const*>(input), num_row,
        static_cast<double*>(output), *config_);
  } else {
    ANET_TREES_LOG(FATAL) << "Unexpected type spec: " << input_type_str;
  }
  API_END();
}

int AnetTreesPredictorPredictSparse(AnetTreesModelHandle model, void const* data, char const* input_type,
    std::uint64_t const* col_ind, std::uint64_t const* row_ptr, std::uint64_t num_row, void* output,
    AnetTreesPredictorConfigHandle config) {
  API_BEGIN();
  auto const* model_ = static_cast<anet_trees::Model const*>(model);
  auto const* config_ = static_cast<anet_trees::predictor::Configuration const*>(config);
  std::string input_type_str = std::string(input_type);
  if (input_type_str == "float32") {
    anet_trees::predictor::PredictSparse(*model_, static_cast<float const*>(data), col_ind, row_ptr,
        num_row, static_cast<float*>(output), *config_);
  } else if (input_type_str == "float64") {
    anet_trees::predictor::PredictSparse(*model_, static_cast<double const*>(data), col_ind, row_ptr,
        num_row, static_cast<double*>(output), *config_);
  } else {
    ANET_TREES_LOG(FATAL) << "Unexpected type spec: " << input_type_str;
  }
  API_END();
}
