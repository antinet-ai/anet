/*!
 * Copyright (c) 2023 by Contributors
 * \file model_builder.cc
 * \brief C API for frontend functions
 */

#include <cstddef>
#include <cstdint>

#include <anet_trees/c_api.h>
#include <anet_trees/c_api_error.h>
#include <anet_trees/enum/operator.h>
#include <anet_trees/model_builder.h>
#include <anet_trees/tree.h>

int AnetTreesGetModelBuilder(char const* json_str, AnetTreesModelBuilderHandle* out) {
  API_BEGIN();
  auto builder = anet_trees::model_builder::GetModelBuilder(json_str);
  *out = static_cast<AnetTreesModelBuilderHandle>(builder.release());
  API_END();
}

int AnetTreesDeleteModelBuilder(AnetTreesModelBuilderHandle model_builder) {
  API_BEGIN();
  delete static_cast<anet_trees::model_builder::ModelBuilder*>(model_builder);
  API_END();
}

int AnetTreesModelBuilderStartTree(AnetTreesModelBuilderHandle model_builder) {
  API_BEGIN();
  auto* builder_ = static_cast<anet_trees::model_builder::ModelBuilder*>(model_builder);
  builder_->StartTree();
  API_END();
}

int AnetTreesModelBuilderEndTree(AnetTreesModelBuilderHandle model_builder) {
  API_BEGIN();
  auto* builder_ = static_cast<anet_trees::model_builder::ModelBuilder*>(model_builder);
  builder_->EndTree();
  API_END();
}

int AnetTreesModelBuilderStartNode(AnetTreesModelBuilderHandle model_builder, int node_key) {
  API_BEGIN();
  auto* builder_ = static_cast<anet_trees::model_builder::ModelBuilder*>(model_builder);
  builder_->StartNode(node_key);
  API_END();
}

int AnetTreesModelBuilderEndNode(AnetTreesModelBuilderHandle model_builder) {
  API_BEGIN();
  auto* builder_ = static_cast<anet_trees::model_builder::ModelBuilder*>(model_builder);
  builder_->EndNode();
  API_END();
}

int AnetTreesModelBuilderNumericalTest(AnetTreesModelBuilderHandle model_builder,
    std::int32_t split_index, double threshold, int default_left, char const* cmp,
    int left_child_key, int right_child_key) {
  API_BEGIN();
  auto* builder_ = static_cast<anet_trees::model_builder::ModelBuilder*>(model_builder);
  anet_trees::Operator cmp_ = anet_trees::OperatorFromString(cmp);
  builder_->NumericalTest(
      split_index, threshold, default_left, cmp_, left_child_key, right_child_key);
  API_END();
}

int AnetTreesModelBuilderCategoricalTest(AnetTreesModelBuilderHandle model_builder,
    std::int32_t split_index, int default_left, std::uint32_t const* category_list,
    std::size_t category_list_len, int category_list_right_child, int left_child_key,
    int right_child_key) {
  API_BEGIN();
  auto* builder_ = static_cast<anet_trees::model_builder::ModelBuilder*>(model_builder);
  std::vector<std::uint32_t> category_list_(category_list, category_list + category_list_len);
  builder_->CategoricalTest(split_index, default_left, category_list_,
      category_list_right_child == 1, left_child_key, right_child_key);
  API_END();
}

int AnetTreesModelBuilderLeafScalar(AnetTreesModelBuilderHandle model_builder, double leaf_value) {
  API_BEGIN();
  auto* builder_ = static_cast<anet_trees::model_builder::ModelBuilder*>(model_builder);
  builder_->LeafScalar(leaf_value);
  API_END();
}

int AnetTreesModelBuilderLeafVectorFloat32(AnetTreesModelBuilderHandle model_builder,
    float const* leaf_vector, std::size_t leaf_vector_len) {
  API_BEGIN();
  auto* builder_ = static_cast<anet_trees::model_builder::ModelBuilder*>(model_builder);
  builder_->LeafVector(std::vector<float>(leaf_vector, leaf_vector + leaf_vector_len));
  API_END();
}

int AnetTreesModelBuilderLeafVectorFloat64(AnetTreesModelBuilderHandle model_builder,
    double const* leaf_vector, std::size_t leaf_vector_len) {
  API_BEGIN();
  auto* builder_ = static_cast<anet_trees::model_builder::ModelBuilder*>(model_builder);
  builder_->LeafVector(std::vector<double>(leaf_vector, leaf_vector + leaf_vector_len));
  API_END();
}

int AnetTreesModelBuilderGain(AnetTreesModelBuilderHandle model_builder, double gain) {
  API_BEGIN();
  auto* builder_ = static_cast<anet_trees::model_builder::ModelBuilder*>(model_builder);
  builder_->Gain(gain);
  API_END();
}

int AnetTreesModelBuilderDataCount(
    AnetTreesModelBuilderHandle model_builder, std::uint64_t data_count) {
  API_BEGIN();
  auto* builder_ = static_cast<anet_trees::model_builder::ModelBuilder*>(model_builder);
  builder_->DataCount(data_count);
  API_END();
}

int AnetTreesModelBuilderSumHess(AnetTreesModelBuilderHandle model_builder, double sum_hess) {
  API_BEGIN();
  auto* builder_ = static_cast<anet_trees::model_builder::ModelBuilder*>(model_builder);
  builder_->SumHess(sum_hess);
  API_END();
}

int AnetTreesModelBuilderCommitModel(
    AnetTreesModelBuilderHandle model_builder, AnetTreesModelHandle* out) {
  API_BEGIN();
  auto* builder_ = static_cast<anet_trees::model_builder::ModelBuilder*>(model_builder);
  auto model = builder_->CommitModel();
  *out = static_cast<AnetTreesModelHandle>(model.release());
  API_END();
}
