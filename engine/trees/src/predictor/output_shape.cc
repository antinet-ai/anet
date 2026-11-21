/*!
 * Copyright (c) 2023 by Contributors
 * \file output_shape.cc
 * \brief Compute output shape for Predictor, so that callers can allocate sufficient space
 *        to hold outputs.
 */
#include <algorithm>
#include <cstdint>
#include <vector>

#include <anet_trees/predictor.h>
#include <anet_trees/tree.h>

namespace anet_trees::predictor {

std::vector<std::uint64_t> GetOutputShape(
    Model const& model, std::uint64_t num_row, Configuration const& config) {
  auto const num_tree = model.GetNumTree();
  auto const max_num_class = static_cast<std::uint64_t>(
      *std::max_element(model.num_class.Data(), model.num_class.Data() + model.num_target));
  switch (config.pred_kind) {
  case PredictKind::kPredictDefault:
  case PredictKind::kPredictRaw:
    if (model.num_target > 1) {
      return {num_row, static_cast<std::uint64_t>(model.num_target), max_num_class};
    } else {
      return {num_row, 1, max_num_class};
    }
  case PredictKind::kPredictLeafID:
    return {num_row, num_tree};
  case PredictKind::kPredictPerTree:
    return {num_row, num_tree,
        static_cast<std::uint64_t>(model.leaf_vector_shape[0]) * model.leaf_vector_shape[1]};
  default:
    ANET_TREES_LOG(FATAL) << "Unsupported model type: " << static_cast<int>(config.pred_kind);
    return {};
  }
}

}  // namespace anet_trees::predictor
