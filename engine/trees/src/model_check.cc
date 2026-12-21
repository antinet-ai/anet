/*!
 * \file model_check.cc
 * \brief Checks a deserialized model before its first prediction (specs/0081 TRE-4).
 *
 * The predictor trusts every index in the model: child links, split features, leaf vector and
 * category ranges, and the target and class of each tree. Each of those is checked here once at
 * load, so a prediction can only read inside the model and the input row and write inside the
 * output it was given.
 */
#include <anet_trees/model_check.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <anet_trees/enum/operator.h>
#include <anet_trees/enum/task_type.h>
#include <anet_trees/enum/tree_node_type.h>
#include <anet_trees/error.h>
#include <anet_trees/tree.h>

namespace anet_trees {

namespace {

constexpr char const* kKnownPostprocessors[] = {"identity", "signed_square", "hinge", "sigmoid",
    "exponential", "exponential_standard_ratio", "logarithm_one_plus_exp", "identity_multiclass",
    "softmax", "multiclass_ova"};

[[noreturn]] void Refuse(std::string const& message) {
  throw Error(message);
}

std::string TreeNode(std::size_t tree_id, std::int64_t node_id) {
  return "tree " + std::to_string(tree_id) + ", node " + std::to_string(node_id);
}

void CheckDimension(std::int64_t value, char const* name) {
  if (value < 1 || value > kMaxModelDimension) {
    Refuse(std::string(name) + " is " + std::to_string(value) + ", outside 1 to "
           + std::to_string(kMaxModelDimension));
  }
}

struct TreeShape {
  std::int32_t target_id;
  std::int32_t class_id;
  std::int64_t leaf_vector_size;
  bool scalar_leaves_allowed;
};

template <typename ArrayT>
void CheckNodeArray(ArrayT const& array, std::size_t num_nodes, std::size_t tree_id,
    char const* name, bool may_be_empty) {
  if (array.Size() == num_nodes || (may_be_empty && array.Empty())) {
    return;
  }
  Refuse("tree " + std::to_string(tree_id) + ": " + name + " has " + std::to_string(array.Size())
         + " entries for " + std::to_string(num_nodes) + " nodes");
}

}  // namespace

namespace detail {

// Reads the tree's private arrays; the tree class names it a friend for this check alone.
struct TreeCheck {
  template <typename ThresholdT, typename LeafOutputT>
  static void Check(Tree<ThresholdT, LeafOutputT> const& tree, std::size_t tree_id,
      std::int32_t num_feature, TreeShape const& shape);
};

template <typename ThresholdT, typename LeafOutputT>
void TreeCheck::Check(Tree<ThresholdT, LeafOutputT> const& tree, std::size_t tree_id,
    std::int32_t num_feature, TreeShape const& shape) {
  if (tree.num_nodes < 1) {
    Refuse("tree " + std::to_string(tree_id) + " has no nodes");
  }
  auto const num_nodes = static_cast<std::size_t>(tree.num_nodes);
  CheckNodeArray(tree.node_type_, num_nodes, tree_id, "the node types", false);
  CheckNodeArray(tree.cleft_, num_nodes, tree_id, "the left children", false);
  CheckNodeArray(tree.cright_, num_nodes, tree_id, "the right children", false);
  CheckNodeArray(tree.split_index_, num_nodes, tree_id, "the split features", false);
  CheckNodeArray(tree.default_left_, num_nodes, tree_id, "the missing-value directions", false);
  CheckNodeArray(tree.leaf_value_, num_nodes, tree_id, "the leaf values", false);
  CheckNodeArray(tree.threshold_, num_nodes, tree_id, "the thresholds", false);
  CheckNodeArray(tree.cmp_, num_nodes, tree_id, "the comparison operators", false);
  CheckNodeArray(tree.category_list_right_child_, num_nodes, tree_id,
      "the category directions", false);
  CheckNodeArray(tree.leaf_vector_begin_, num_nodes, tree_id, "the leaf vector starts", false);
  CheckNodeArray(tree.leaf_vector_end_, num_nodes, tree_id, "the leaf vector ends", false);
  CheckNodeArray(tree.category_list_begin_, num_nodes, tree_id, "the category list starts", false);
  CheckNodeArray(tree.category_list_end_, num_nodes, tree_id, "the category list ends", false);
  CheckNodeArray(tree.data_count_, num_nodes, tree_id, "the data counts", true);
  CheckNodeArray(tree.data_count_present_, num_nodes, tree_id, "the data count flags", true);
  CheckNodeArray(tree.sum_hess_, num_nodes, tree_id, "the hessian sums", true);
  CheckNodeArray(tree.sum_hess_present_, num_nodes, tree_id, "the hessian sum flags", true);
  CheckNodeArray(tree.gain_, num_nodes, tree_id, "the gains", true);
  CheckNodeArray(tree.gain_present_, num_nodes, tree_id, "the gain flags", true);

  std::vector<bool> reached(num_nodes, false);
  std::vector<std::pair<std::int64_t, std::int32_t>> pending{{0, 0}};
  reached[0] = true;
  while (!pending.empty()) {
    auto const [node_id, depth] = pending.back();
    pending.pop_back();
    auto const node = static_cast<std::size_t>(node_id);
    if (tree.cleft_[node] == -1) {
      if (tree.node_type_[node] != TreeNodeType::kLeafNode) {
        Refuse(TreeNode(tree_id, node_id) + " has no children but is not a leaf");
      }
      auto const begin = tree.leaf_vector_begin_[node];
      auto const end = tree.leaf_vector_end_[node];
      if (begin == end) {
        if (!shape.scalar_leaves_allowed) {
          Refuse(TreeNode(tree_id, node_id)
                 + " holds a single value, but the tree's outputs need a leaf vector of "
                 + std::to_string(shape.leaf_vector_size));
        }
      } else if (begin > end || end > tree.leaf_vector_.Size()
                 || static_cast<std::int64_t>(end - begin) != shape.leaf_vector_size) {
        Refuse(TreeNode(tree_id, node_id) + " has a leaf vector from " + std::to_string(begin)
               + " to " + std::to_string(end) + ", which is not " + std::to_string(shape.leaf_vector_size)
               + " values inside the tree's " + std::to_string(tree.leaf_vector_.Size()));
      }
      continue;
    }
    if (depth >= kMaxTreeDepth) {
      Refuse(TreeNode(tree_id, node_id) + " is deeper than " + std::to_string(kMaxTreeDepth));
    }
    auto const split = tree.split_index_[node];
    if (split < 0 || split >= num_feature) {
      Refuse(TreeNode(tree_id, node_id) + " splits on feature " + std::to_string(split)
             + " of a model with " + std::to_string(num_feature) + " features");
    }
    auto const node_type = tree.node_type_[node];
    if (node_type == TreeNodeType::kNumericalTestNode) {
      auto const op = tree.cmp_[node];
      if (op != Operator::kEQ && op != Operator::kLT && op != Operator::kLE && op != Operator::kGT
          && op != Operator::kGE) {
        Refuse(TreeNode(tree_id, node_id) + " has the unknown comparison operator "
               + std::to_string(static_cast<int>(op)));
      }
    } else if (node_type == TreeNodeType::kCategoricalTestNode) {
      auto const begin = tree.category_list_begin_[node];
      auto const end = tree.category_list_end_[node];
      if (begin > end || end > tree.category_list_.Size()) {
        Refuse(TreeNode(tree_id, node_id) + " has a category list from " + std::to_string(begin)
               + " to " + std::to_string(end) + " outside the tree's "
               + std::to_string(tree.category_list_.Size()) + " categories");
      }
    } else {
      Refuse(TreeNode(tree_id, node_id) + " has children but the node type "
             + std::to_string(static_cast<int>(node_type)));
    }
    for (std::int64_t const child : {static_cast<std::int64_t>(tree.cleft_[node]),
             static_cast<std::int64_t>(tree.cright_[node])}) {
      if (child < 0 || static_cast<std::size_t>(child) >= num_nodes) {
        Refuse(TreeNode(tree_id, node_id) + " links to node " + std::to_string(child)
               + " of a tree with " + std::to_string(num_nodes) + " nodes");
      }
      if (reached[static_cast<std::size_t>(child)]) {
        Refuse(TreeNode(tree_id, node_id) + " links to node " + std::to_string(child)
               + ", which another link already reaches");
      }
      reached[static_cast<std::size_t>(child)] = true;
      pending.emplace_back(child, depth + 1);
    }
  }
}

}  // namespace detail

void CheckModelForPrediction(Model const& model) {
  CheckDimension(model.num_feature, "num_feature");
  CheckDimension(model.num_target, "num_target");
  if (model.task_type > TaskType::kIsolationForest) {
    Refuse("the task type " + std::to_string(static_cast<int>(model.task_type)) + " is unknown");
  }
  auto const num_target = static_cast<std::size_t>(model.num_target);
  if (model.num_class.Size() != num_target) {
    Refuse("num_class has " + std::to_string(model.num_class.Size()) + " entries for "
           + std::to_string(num_target) + " targets");
  }
  std::int32_t max_num_class = 0;
  std::int32_t min_num_class = kMaxModelDimension;
  for (std::size_t target = 0; target < num_target; ++target) {
    CheckDimension(model.num_class[target], "a target's class count");
    max_num_class = std::max(max_num_class, model.num_class[target]);
    min_num_class = std::min(min_num_class, model.num_class[target]);
  }
  auto const outputs_per_row = static_cast<std::int64_t>(model.num_target) * max_num_class;
  if (outputs_per_row > kMaxModelDimension) {
    Refuse("the model writes " + std::to_string(outputs_per_row) + " outputs per row, above "
           + std::to_string(kMaxModelDimension));
  }
  if (model.leaf_vector_shape.Size() != 2) {
    Refuse("the leaf vector shape has " + std::to_string(model.leaf_vector_shape.Size())
           + " dimensions, not 2");
  }
  if (model.base_scores.Size() != static_cast<std::size_t>(outputs_per_row)) {
    Refuse("base_scores has " + std::to_string(model.base_scores.Size()) + " entries for "
           + std::to_string(outputs_per_row) + " outputs");
  }
  for (std::size_t i = 0; i < model.base_scores.Size(); ++i) {
    if (!std::isfinite(model.base_scores[i])) {
      Refuse("base_scores[" + std::to_string(i) + "] is not finite");
    }
  }
  bool const postprocessor_known
      = std::any_of(std::begin(kKnownPostprocessors), std::end(kKnownPostprocessors),
          [&](char const* name) { return model.postprocessor == name; });
  if (!postprocessor_known) {
    Refuse("the post-processor \"" + model.postprocessor + "\" is unknown");
  }
  if ((model.postprocessor == "sigmoid" || model.postprocessor == "multiclass_ova")
      && (!std::isfinite(model.sigmoid_alpha) || model.sigmoid_alpha <= 0.0f)) {
    Refuse("sigmoid_alpha must be finite and positive");
  }
  if (model.postprocessor == "exponential_standard_ratio"
      && (!std::isfinite(model.ratio_c) || model.ratio_c <= 0.0f)) {
    Refuse("ratio_c must be finite and positive");
  }
  std::size_t const num_tree = model.GetNumTree();
  if (num_tree == 0 || num_tree > kMaxTreeCount) {
    Refuse("num_tree is " + std::to_string(num_tree) + ", outside 1 to "
           + std::to_string(kMaxTreeCount));
  }
  if (model.target_id.Size() != num_tree || model.class_id.Size() != num_tree) {
    Refuse("target_id and class_id have " + std::to_string(model.target_id.Size()) + " and "
           + std::to_string(model.class_id.Size()) + " entries for " + std::to_string(num_tree)
           + " trees");
  }
  std::vector<bool> covered;
  bool all_covered = false;
  if (model.average_tree_output) {
    covered.assign(static_cast<std::size_t>(outputs_per_row), false);
  }
  std::int32_t const shape_rows = model.leaf_vector_shape[0];
  std::int32_t const shape_columns = model.leaf_vector_shape[1];
  std::visit(
      [&](auto&& concrete_model) {
        for (std::size_t tree_id = 0; tree_id < num_tree; ++tree_id) {
          std::int32_t const target_id = model.target_id[tree_id];
          std::int32_t const class_id = model.class_id[tree_id];
          if (target_id < -1 || target_id >= model.num_target) {
            Refuse("tree " + std::to_string(tree_id) + " writes target " + std::to_string(target_id)
                   + " of " + std::to_string(model.num_target));
          }
          std::int32_t const class_bound
              = target_id == -1 ? min_num_class : model.num_class[target_id];
          if (class_id < -1 || class_id >= class_bound) {
            Refuse("tree " + std::to_string(tree_id) + " writes class " + std::to_string(class_id)
                   + ", but its target has " + std::to_string(class_bound) + " classes");
          }
          if (model.average_tree_output && !all_covered) {
            if (target_id == -1 && class_id == -1) {
              all_covered = true;
            } else if (target_id == -1) {
              for (std::int32_t t = 0; t < model.num_target; ++t) {
                covered[static_cast<std::size_t>(t) * max_num_class + class_id] = true;
              }
            } else if (class_id == -1) {
              for (std::int32_t c = 0; c < model.num_class[target_id]; ++c) {
                covered[static_cast<std::size_t>(target_id) * max_num_class + c] = true;
              }
            } else {
              covered[static_cast<std::size_t>(target_id) * max_num_class + class_id] = true;
            }
          }
          std::int32_t const expected_rows = target_id == -1 ? model.num_target : 1;
          std::int32_t const expected_columns = class_id == -1 ? max_num_class : 1;
          if (shape_rows != expected_rows || shape_columns != expected_columns) {
            Refuse("tree " + std::to_string(tree_id) + " needs a leaf vector shape of "
                   + std::to_string(expected_rows) + " by " + std::to_string(expected_columns)
                   + ", and the model declares " + std::to_string(shape_rows) + " by "
                   + std::to_string(shape_columns));
          }
          TreeShape const shape{target_id, class_id,
              static_cast<std::int64_t>(expected_rows) * expected_columns,
              target_id != -1 && class_id != -1};
          detail::TreeCheck::Check(concrete_model.trees[tree_id], tree_id, model.num_feature, shape);
        }
      },
      model.variant_);
  if (model.average_tree_output && !all_covered) {
    for (std::int32_t t = 0; t < model.num_target; ++t) {
      for (std::int32_t c = 0; c < model.num_class[t]; ++c) {
        if (!covered[static_cast<std::size_t>(t) * max_num_class + c]) {
          Refuse("target " + std::to_string(t) + ", class " + std::to_string(c)
                 + " has no trees to average");
        }
      }
    }
  }
}

}  // namespace anet_trees
