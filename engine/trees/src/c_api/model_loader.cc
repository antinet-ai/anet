/*!
 * Copyright (c) 2023 by Contributors
 * \file model_loader.cc
 * \brief C API for frontend functions
 */

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include <anet_trees/c_api.h>
#include <anet_trees/c_api_error.h>
#include <anet_trees/model_loader.h>
#include <anet_trees/tree.h>

#include "./c_api_utils.h"

int AnetTreesLoadXGBoostModelLegacyBinary(
    char const* filename, [[maybe_unused]] char const* config_json, AnetTreesModelHandle* out) {
  // config_json is unused for now
  API_BEGIN();
  std::unique_ptr<anet_trees::Model> model
      = anet_trees::model_loader::LoadXGBoostModelLegacyBinary(filename);
  *out = static_cast<AnetTreesModelHandle>(model.release());
  API_END();
}

int AnetTreesLoadXGBoostModelLegacyBinaryFromMemoryBuffer(void const* buf, std::uint64_t len,
    [[maybe_unused]] char const* config_json, AnetTreesModelHandle* out) {
  // config_json is unused for now
  API_BEGIN();
  std::unique_ptr<anet_trees::Model> model
      = anet_trees::model_loader::LoadXGBoostModelLegacyBinary(buf, len);
  *out = static_cast<AnetTreesModelHandle>(model.release());
  API_END();
}

int AnetTreesLoadXGBoostModel(
    char const* filename, char const* config_json, AnetTreesModelHandle* out) {
  ANET_TREES_LOG(WARNING) << "AnetTreesLoadXGBoostModel() is deprecated. Please use "
                        << "AnetTreesLoadXGBoostModelJSON() instead.";
  return AnetTreesLoadXGBoostModelJSON(filename, config_json, out);
}

int AnetTreesLoadXGBoostModelFromString(
    char const* json_str, std::size_t length, char const* config_json, AnetTreesModelHandle* out) {
  ANET_TREES_LOG(WARNING) << "AnetTreesLoadXGBoostModelFromString() is deprecated. Please use "
                        << "AnetTreesLoadXGBoostModelFromJSONString() instead.";
  return AnetTreesLoadXGBoostModelFromJSONString(json_str, length, config_json, out);
}

int AnetTreesLoadXGBoostModelJSON(
    char const* filename, char const* config_json, AnetTreesModelHandle* out) {
  API_BEGIN();
  std::unique_ptr<anet_trees::Model> model
      = anet_trees::model_loader::LoadXGBoostModelJSON(filename, config_json);
  *out = static_cast<AnetTreesModelHandle>(model.release());
  API_END();
}

int AnetTreesLoadXGBoostModelFromJSONString(
    char const* json_str, std::size_t length, char const* config_json, AnetTreesModelHandle* out) {
  API_BEGIN();
  std::unique_ptr<anet_trees::Model> model = anet_trees::model_loader::LoadXGBoostModelFromJSONString(
      std::string_view{json_str, length}, config_json);
  *out = static_cast<AnetTreesModelHandle>(model.release());
  API_END();
}

int AnetTreesLoadXGBoostModelUBJSON(
    char const* filename, char const* config_json, AnetTreesModelHandle* out) {
  API_BEGIN();
  std::unique_ptr<anet_trees::Model> model
      = anet_trees::model_loader::LoadXGBoostModelUBJSON(filename, config_json);
  *out = static_cast<AnetTreesModelHandle>(model.release());
  API_END();
}

int AnetTreesLoadXGBoostModelFromUBJSONString(
    char const* ubjson_str, std::size_t length, char const* config_json, AnetTreesModelHandle* out) {
  API_BEGIN();
  std::unique_ptr<anet_trees::Model> model = anet_trees::model_loader::LoadXGBoostModelFromUBJSONString(
      std::string_view{ubjson_str, length}, config_json);
  *out = static_cast<AnetTreesModelHandle>(model.release());
  API_END();
}

int AnetTreesDetectXGBoostFormat(char const* filename, char const** out_str) {
  API_BEGIN();
  std::string& ret_str = anet_trees::c_api::ReturnValueStore::Get()->ret_str;
  ret_str = anet_trees::model_loader::DetectXGBoostFormat(filename);
  *out_str = ret_str.c_str();
  API_END();
}

int AnetTreesLoadLightGBMModel(
    char const* filename, [[maybe_unused]] char const* config_json, AnetTreesModelHandle* out) {
  // config_json is unused for now
  API_BEGIN();
  std::unique_ptr<anet_trees::Model> model = anet_trees::model_loader::LoadLightGBMModel(filename);
  *out = static_cast<AnetTreesModelHandle>(model.release());
  API_END();
}

ANET_TREES_DLL int AnetTreesLoadLightGBMModelFromString(
    char const* model_str, [[maybe_unused]] char const* config_json, AnetTreesModelHandle* out) {
  // config_json is unused for now
  API_BEGIN();
  std::unique_ptr<anet_trees::Model> model
      = anet_trees::model_loader::LoadLightGBMModelFromString(model_str);
  *out = static_cast<AnetTreesModelHandle>(model.release());
  API_END();
}
