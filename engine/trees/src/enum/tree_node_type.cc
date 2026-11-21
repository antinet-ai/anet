/*!
 * Copyright (c) 2023 by Contributors
 * \file tree_node_type.cc
 * \brief Utilities for NodeType enum
 */

#include <string>

#include <anet_trees/enum/tree_node_type.h>
#include <anet_trees/logging.h>

namespace anet_trees {

std::string TreeNodeTypeToString(TreeNodeType type) {
  switch (type) {
  case TreeNodeType::kLeafNode:
    return "leaf_node";
  case TreeNodeType::kNumericalTestNode:
    return "numerical_test_node";
  case TreeNodeType::kCategoricalTestNode:
    return "categorical_test_node";
  default:
    return "";
  }
}

TreeNodeType TreeNodeTypeFromString(std::string const& name) {
  if (name == "leaf_node") {
    return TreeNodeType::kLeafNode;
  } else if (name == "numerical_test_node") {
    return TreeNodeType::kNumericalTestNode;
  } else if (name == "categorical_test_node") {
    return TreeNodeType::kCategoricalTestNode;
  } else {
    ANET_TREES_LOG(FATAL) << "Unknown split type: " << name;
    return TreeNodeType::kLeafNode;
  }
}

}  // namespace anet_trees
