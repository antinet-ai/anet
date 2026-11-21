/*!
 * Copyright (c) 2023 by Contributors
 * \file sklearn.cc
 * \brief C API for scikit-learn loader functions
 */

#include <cstdint>
#include <string>

#include <anet_trees/c_api.h>
#include <anet_trees/c_api_error.h>
#include <anet_trees/model_loader.h>
#include <anet_trees/tree.h>

int AnetTreesLoadSKLearnRandomForestRegressor(int n_estimators, int n_features, int n_targets,
    std::int64_t const* node_count, std::int64_t const** children_left,
    std::int64_t const** children_right, std::int64_t const** feature, double const** threshold,
    double const** value, std::int64_t const** n_node_samples,
    double const** weighted_n_node_samples, double const** impurity, AnetTreesModelHandle* out) {
  ANET_TREES_LOG(WARNING) << "AnetTreesLoadSKLearnRandomForestRegressor() is deprecated. Please use "
                        << "AnetTreesLoadSKLearnRandomForestRegressorEx() instead.";
  return AnetTreesLoadSKLearnRandomForestRegressorEx(n_estimators, n_features, n_targets, node_count,
      children_left, children_right, feature, threshold, value, nullptr, n_node_samples,
      weighted_n_node_samples, impurity, out);
}

int AnetTreesLoadSKLearnRandomForestRegressorEx(int n_estimators, int n_features, int n_targets,
    std::int64_t const* node_count, std::int64_t const** children_left,
    std::int64_t const** children_right, std::int64_t const** feature, double const** threshold,
    double const** value, std::uint8_t const** missing_go_to_left,
    std::int64_t const** n_node_samples, double const** weighted_n_node_samples,
    double const** impurity, AnetTreesModelHandle* out) {
  API_BEGIN();
  auto model = anet_trees::model_loader::sklearn::LoadRandomForestRegressor(n_estimators, n_features,
      n_targets, node_count, children_left, children_right, feature, threshold, value,
      missing_go_to_left, n_node_samples, weighted_n_node_samples, impurity);
  *out = static_cast<AnetTreesModelHandle>(model.release());
  API_END();
}

int AnetTreesLoadSKLearnIsolationForest(int n_estimators, int n_features,
    std::int64_t const* node_count, std::int64_t const** children_left,
    std::int64_t const** children_right, std::int64_t const** feature, double const** threshold,
    double const** value, std::int64_t const** n_node_samples,
    double const** weighted_n_node_samples, double const** impurity, double ratio_c,
    AnetTreesModelHandle* out) {
  ANET_TREES_LOG(WARNING) << "AnetTreesLoadSKLearnIsolationForest() is deprecated. Please use "
                        << "AnetTreesLoadSKLearnIsolationForestEx() instead.";
  return AnetTreesLoadSKLearnIsolationForestEx(n_estimators, n_features, node_count, children_left,
      children_right, feature, threshold, value, nullptr, n_node_samples, weighted_n_node_samples,
      impurity, ratio_c, -0.5, out);
}

int AnetTreesLoadSKLearnIsolationForestEx(int n_estimators, int n_features,
    std::int64_t const* node_count, std::int64_t const** children_left,
    std::int64_t const** children_right, std::int64_t const** feature, double const** threshold,
    double const** value, std::uint8_t const** missing_go_to_left,
    std::int64_t const** n_node_samples, double const** weighted_n_node_samples,
    double const** impurity, double ratio_c, double offset, AnetTreesModelHandle* out) {
  API_BEGIN();
  auto model = anet_trees::model_loader::sklearn::LoadIsolationForest(n_estimators, n_features,
      node_count, children_left, children_right, feature, threshold, value, missing_go_to_left,
      n_node_samples, weighted_n_node_samples, impurity, ratio_c, offset);
  *out = static_cast<AnetTreesModelHandle>(model.release());
  API_END();
}

int AnetTreesLoadSKLearnRandomForestClassifier(int n_estimators, int n_features, int n_targets,
    std::int32_t const* n_classes, std::int64_t const* node_count,
    std::int64_t const** children_left, std::int64_t const** children_right,
    std::int64_t const** feature, double const** threshold, double const** value,
    std::int64_t const** n_node_samples, double const** weighted_n_node_samples,
    double const** impurity, AnetTreesModelHandle* out) {
  ANET_TREES_LOG(WARNING) << "AnetTreesLoadSKLearnRandomForestClassifier() is deprecated. Please use "
                        << "AnetTreesLoadSKLearnRandomForestClassifierEx() instead.";
  return AnetTreesLoadSKLearnRandomForestClassifierEx(n_estimators, n_features, n_targets, n_classes,
      node_count, children_left, children_right, feature, threshold, value, nullptr, n_node_samples,
      weighted_n_node_samples, impurity, out);
}

int AnetTreesLoadSKLearnRandomForestClassifierEx(int n_estimators, int n_features, int n_targets,
    std::int32_t const* n_classes, std::int64_t const* node_count,
    std::int64_t const** children_left, std::int64_t const** children_right,
    std::int64_t const** feature, double const** threshold, double const** value,
    std::uint8_t const** missing_go_to_left, std::int64_t const** n_node_samples,
    double const** weighted_n_node_samples, double const** impurity, AnetTreesModelHandle* out) {
  API_BEGIN();
  auto model = anet_trees::model_loader::sklearn::LoadRandomForestClassifier(n_estimators, n_features,
      n_targets, n_classes, node_count, children_left, children_right, feature, threshold, value,
      missing_go_to_left, n_node_samples, weighted_n_node_samples, impurity);
  *out = static_cast<AnetTreesModelHandle>(model.release());
  API_END();
}

int AnetTreesLoadSKLearnGradientBoostingRegressor(int n_iter, int n_features,
    std::int64_t const* node_count, std::int64_t const** children_left,
    std::int64_t const** children_right, std::int64_t const** feature, double const** threshold,
    double const** value, std::int64_t const** n_node_samples,
    double const** weighted_n_node_samples, double const** impurity, double const* base_scores,
    AnetTreesModelHandle* out) {
  API_BEGIN();
  auto model = anet_trees::model_loader::sklearn::LoadGradientBoostingRegressor(n_iter, n_features,
      node_count, children_left, children_right, feature, threshold, value, n_node_samples,
      weighted_n_node_samples, impurity, base_scores);
  *out = static_cast<AnetTreesModelHandle>(model.release());
  API_END();
}

int AnetTreesLoadSKLearnGradientBoostingClassifier(int n_iter, int n_features, int n_classes,
    std::int64_t const* node_count, std::int64_t const** children_left,
    std::int64_t const** children_right, std::int64_t const** feature, double const** threshold,
    double const** value, std::int64_t const** n_node_samples,
    double const** weighted_n_node_samples, double const** impurity, double const* base_scores,
    AnetTreesModelHandle* out) {
  API_BEGIN();
  auto model = anet_trees::model_loader::sklearn::LoadGradientBoostingClassifier(n_iter, n_features,
      n_classes, node_count, children_left, children_right, feature, threshold, value,
      n_node_samples, weighted_n_node_samples, impurity, base_scores);
  *out = static_cast<AnetTreesModelHandle>(model.release());
  API_END();
}

int AnetTreesLoadSKLearnHistGradientBoostingRegressor(int n_iter, int n_features,
    std::int64_t const* node_count, void const** nodes, int expected_sizeof_node_struct,
    std::uint32_t n_categorical_splits, std::uint32_t const** raw_left_cat_bitsets,
    std::uint32_t const* known_cat_bitsets, std::uint32_t const* known_cat_bitsets_offset_map,
    std::int32_t const* features_map, std::int64_t const** categories_map,
    double const* base_scores, AnetTreesModelHandle* out) {
  ANET_TREES_LOG(WARNING)
      << "AnetTreesLoadSKLearnHistGradientBoostingRegressor() is deprecated. Please use "
      << "AnetTreesLoadSKLearnHistGradientBoostingRegressorEx() instead.";
  return AnetTreesLoadSKLearnHistGradientBoostingRegressorEx(n_iter, n_features, node_count, nodes,
      expected_sizeof_node_struct, n_categorical_splits, raw_left_cat_bitsets, known_cat_bitsets,
      known_cat_bitsets_offset_map, features_map, categories_map, base_scores, "squared_error",
      out);
}

int AnetTreesLoadSKLearnHistGradientBoostingRegressorEx(int n_iter, int n_features,
    std::int64_t const* node_count, void const** nodes, int expected_sizeof_node_struct,
    std::uint32_t n_categorical_splits, std::uint32_t const** raw_left_cat_bitsets,
    std::uint32_t const* known_cat_bitsets, std::uint32_t const* known_cat_bitsets_offset_map,
    std::int32_t const* features_map, std::int64_t const** categories_map,
    double const* base_scores, char const* loss_function, AnetTreesModelHandle* out) {
  API_BEGIN();
  auto model = anet_trees::model_loader::sklearn::LoadHistGradientBoostingRegressor(n_iter,
      n_features, node_count, nodes, expected_sizeof_node_struct, n_categorical_splits,
      raw_left_cat_bitsets, known_cat_bitsets, known_cat_bitsets_offset_map, features_map,
      categories_map, base_scores, std::string{loss_function});
  *out = static_cast<AnetTreesModelHandle>(model.release());
  API_END();
}

int AnetTreesLoadSKLearnHistGradientBoostingClassifier(int n_iter, int n_features, int n_classes,
    std::int64_t const* node_count, void const** nodes, int expected_sizeof_node_struct,
    std::uint32_t n_categorical_splits, std::uint32_t const** raw_left_cat_bitsets,
    std::uint32_t const* known_cat_bitsets, std::uint32_t const* known_cat_bitsets_offset_map,
    std::int32_t const* features_map, std::int64_t const** categories_map,
    double const* base_scores, AnetTreesModelHandle* out) {
  API_BEGIN();
  auto model = anet_trees::model_loader::sklearn::LoadHistGradientBoostingClassifier(n_iter,
      n_features, n_classes, node_count, nodes, expected_sizeof_node_struct, n_categorical_splits,
      raw_left_cat_bitsets, known_cat_bitsets, known_cat_bitsets_offset_map, features_map,
      categories_map, base_scores);
  *out = static_cast<AnetTreesModelHandle>(model.release());
  API_END();
}
