/*!
 * Copyright (c) 2023 by Contributors
 * \file model.cc
 * \brief C API for functions to query and modify model objects
 */

#include <algorithm>
#include <cstddef>
#include <string>

#include <anet_trees/c_api.h>
#include <anet_trees/c_api_error.h>
#include <anet_trees/tree.h>

#include "./c_api_utils.h"

int AnetTreesDumpAsJSON(AnetTreesModelHandle handle, int pretty_print, char const** out_json_str) {
  API_BEGIN();
  auto* model_ = static_cast<anet_trees::Model*>(handle);
  std::string& ret_str = anet_trees::c_api::ReturnValueStore::Get()->ret_str;
  ret_str = model_->DumpAsJSON(pretty_print != 0);
  *out_json_str = ret_str.c_str();
  API_END();
}

int AnetTreesGetInputType(AnetTreesModelHandle model, char const** out_str) {
  API_BEGIN();
  auto const* model_ = static_cast<anet_trees::Model const*>(model);
  auto& type_str = anet_trees::c_api::ReturnValueStore::Get()->ret_str;
  type_str = anet_trees::TypeInfoToString(model_->GetThresholdType());
  *out_str = type_str.c_str();
  API_END();
}

int AnetTreesGetOutputType(AnetTreesModelHandle model, char const** out_str) {
  API_BEGIN();
  auto const* model_ = static_cast<anet_trees::Model const*>(model);
  auto& type_str = anet_trees::c_api::ReturnValueStore::Get()->ret_str;
  type_str = anet_trees::TypeInfoToString(model_->GetLeafOutputType());
  *out_str = type_str.c_str();
  API_END();
}

int AnetTreesQueryNumTree(AnetTreesModelHandle model, std::size_t* out) {
  API_BEGIN();
  auto const* model_ = static_cast<anet_trees::Model const*>(model);
  *out = model_->GetNumTree();
  API_END();
}

int AnetTreesQueryNumFeature(AnetTreesModelHandle model, int* out) {
  API_BEGIN();
  auto const* model_ = static_cast<anet_trees::Model const*>(model);
  *out = model_->num_feature;
  API_END();
}

int AnetTreesConcatenateModelObjects(
    AnetTreesModelHandle const* objs, std::size_t len, AnetTreesModelHandle* out) {
  API_BEGIN();
  std::vector<anet_trees::Model const*> model_objs(len, nullptr);
  std::transform(objs, objs + len, model_objs.begin(),
      [](AnetTreesModelHandle e) { return static_cast<anet_trees::Model const*>(e); });
  auto concatenated_model = ConcatenateModelObjects(model_objs);
  *out = static_cast<AnetTreesModelHandle>(concatenated_model.release());
  API_END();
}

int AnetTreesFreeModel(AnetTreesModelHandle handle) {
  API_BEGIN();
  delete static_cast<anet_trees::Model*>(handle);
  API_END();
}

int AnetTreesGetTreeDepth(AnetTreesModelHandle model, std::uint32_t** out, std::size_t* out_len) {
  API_BEGIN();
  auto* model_ = static_cast<anet_trees::Model*>(model);
  auto& ret_depth = anet_trees::c_api::ReturnValueStore::Get()->ret_uint32_vec;
  ret_depth = model_->GetTreeDepth();
  *out = ret_depth.data();
  *out_len = ret_depth.size();
  API_END();
}
