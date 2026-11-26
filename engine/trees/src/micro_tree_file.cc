/*!
 * \file micro_tree_file.cc
 * \brief Writes a model as a micro tree file (specs/0112, ES3-16). Each tree's reachable nodes are
 *        renumbered in preorder from the root, so every child comes after its parent, which is
 *        what the microcontroller's loader requires before it walks a tree.
 */
#include "./micro_tree_file.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

#include <anet_trees/enum/operator.h>
#include <anet_trees/enum/tree_node_type.h>
#include <anet_trees/enum/typeinfo.h>

namespace anet_trees {

namespace {

constexpr std::size_t kHeaderBytes = 64;
constexpr std::size_t kAlignment = 8;
constexpr std::uint64_t kMaxCount = std::uint64_t{1} << 24;

enum NodeKind : std::uint8_t {
  kNumerical = 0,
  kCategorical = 1,
  kLeafValue = 2,
  kLeafVector = 3,
};

// The post-processor codes of micro/include/anet_micro_trees.h, in the tree library's names.
constexpr std::array<char const*, 10> kPostProcessorNames = {"identity", "signed_square", "hinge",
    "sigmoid", "exponential", "exponential_standard_ratio", "logarithm_one_plus_exp",
    "identity_multiclass", "softmax", "multiclass_ova"};

std::uint8_t PostProcessorCode(std::string const& name) {
  for (std::size_t code = 0; code < kPostProcessorNames.size(); ++code) {
    if (name == kPostProcessorNames[code]) {
      return static_cast<std::uint8_t>(code);
    }
  }
  throw std::runtime_error("the micro tree file has no post-processor named " + name);
}

std::uint32_t CheckedCount(std::uint64_t count, char const* what) {
  if (count > kMaxCount) {
    throw std::runtime_error(std::string("the model has too many ") + what +
                             " for a micro tree file");
  }
  return static_cast<std::uint32_t>(count);
}

class Writer {
 public:
  template <typename T>
  void Put(T value) {
    static_assert(std::is_trivially_copyable_v<T>);
    std::uint8_t bytes[sizeof(T)];
    std::memcpy(bytes, &value, sizeof(T));
    bytes_.insert(bytes_.end(), bytes, bytes + sizeof(T));
  }
  void PadToAlignment() {
    while (bytes_.size() % kAlignment != 0) {
      bytes_.push_back(0);
    }
  }
  std::vector<std::uint8_t> Take() {
    return std::move(bytes_);
  }

 private:
  std::vector<std::uint8_t> bytes_;
};

struct NodeRecord {
  std::uint8_t kind = 0;
  std::uint8_t comparison = 0;
  std::uint8_t default_left = 0;
  std::uint8_t category_list_right_child = 0;
  std::uint32_t split_feature = 0;
  std::uint32_t left = 0;
  std::uint32_t right = 0;
  std::uint32_t value_index = 0;
  std::uint32_t count = 0;
  std::uint32_t category_start = 0;
};

struct TreeRecord {
  std::int32_t target = 0;
  std::int32_t class_index = 0;
  std::uint32_t first_node = 0;
  std::uint32_t node_count = 0;
};

template <typename ElementT>
struct Tables {
  std::vector<TreeRecord> trees;
  std::vector<NodeRecord> nodes;
  std::vector<ElementT> values;
  std::vector<std::uint32_t> categories;
};

template <typename ElementT>
void AddTree(Tree<ElementT, ElementT> const& tree, std::int32_t target, std::int32_t class_index,
    Tables<ElementT>& tables) {
  // Preorder from the root: a node's number is given before its children are reached.
  std::vector<int> order;
  std::vector<std::int64_t> new_index(static_cast<std::size_t>(tree.num_nodes), -1);
  std::vector<int> pending{0};
  while (!pending.empty()) {
    int const node = pending.back();
    pending.pop_back();
    if (node < 0 || node >= tree.num_nodes || new_index[node] != -1) {
      throw std::runtime_error("a tree's children do not form a tree");
    }
    new_index[node] = static_cast<std::int64_t>(order.size());
    order.push_back(node);
    if (!tree.IsLeaf(node)) {
      pending.push_back(tree.RightChild(node));
      pending.push_back(tree.LeftChild(node));
    }
  }
  TreeRecord record;
  record.target = target;
  record.class_index = class_index;
  record.first_node = CheckedCount(tables.nodes.size(), "nodes");
  record.node_count = CheckedCount(order.size(), "nodes");
  for (int const node : order) {
    NodeRecord out;
    if (tree.IsLeaf(node)) {
      if (tree.HasLeafVector(node)) {
        std::vector<ElementT> const leaf = tree.LeafVector(node);
        out.kind = kLeafVector;
        out.value_index = CheckedCount(tables.values.size(), "values");
        out.count = CheckedCount(leaf.size(), "values");
        tables.values.insert(tables.values.end(), leaf.begin(), leaf.end());
      } else {
        out.kind = kLeafValue;
        out.value_index = CheckedCount(tables.values.size(), "values");
        out.count = 1;
        tables.values.push_back(tree.LeafValue(node));
      }
    } else {
      out.default_left = tree.DefaultLeft(node) ? 1 : 0;
      out.split_feature = CheckedCount(static_cast<std::uint64_t>(tree.SplitIndex(node)), "features");
      out.left = static_cast<std::uint32_t>(new_index[tree.LeftChild(node)]);
      out.right = static_cast<std::uint32_t>(new_index[tree.RightChild(node)]);
      if (tree.NodeType(node) == TreeNodeType::kCategoricalTestNode) {
        std::vector<std::uint32_t> const categories = tree.CategoryList(node);
        out.kind = kCategorical;
        out.category_list_right_child = tree.CategoryListRightChild(node) ? 1 : 0;
        out.category_start = CheckedCount(tables.categories.size(), "categories");
        out.count = CheckedCount(categories.size(), "categories");
        tables.categories.insert(tables.categories.end(), categories.begin(), categories.end());
      } else {
        out.kind = kNumerical;
        out.comparison = static_cast<std::uint8_t>(tree.ComparisonOp(node));
        out.value_index = CheckedCount(tables.values.size(), "values");
        tables.values.push_back(tree.Threshold(node));
      }
    }
    tables.nodes.push_back(out);
  }
  tables.trees.push_back(record);
}

template <typename ElementT>
std::vector<std::uint8_t> Write(Model const& model, ModelPreset<ElementT, ElementT> const& preset) {
  std::int32_t const max_num_class
      = *std::max_element(model.num_class.Data(), model.num_class.Data() + model.num_target);
  Tables<ElementT> tables;
  for (std::size_t tree_id = 0; tree_id < preset.trees.size(); ++tree_id) {
    AddTree(preset.trees[tree_id], model.target_id[tree_id], model.class_id[tree_id], tables);
  }
  if (model.leaf_vector_shape.Size() != 2
      || model.base_scores.Size()
             != static_cast<std::size_t>(model.num_target) * static_cast<std::size_t>(max_num_class)) {
    throw std::runtime_error("the model's leaf vector shape or base scores have the wrong size");
  }

  Writer writer;
  for (char const letter : {'A', 'N', 'M', 'T'}) {
    writer.Put(static_cast<std::uint8_t>(letter));
  }
  writer.Put(static_cast<std::uint16_t>(1));
  writer.Put(static_cast<std::uint8_t>(sizeof(ElementT) * 8));
  writer.Put(static_cast<std::uint8_t>(model.average_tree_output ? 1 : 0));
  writer.Put(PostProcessorCode(model.postprocessor));
  for (int pad = 0; pad < 3; ++pad) {
    writer.Put(static_cast<std::uint8_t>(0));
  }
  writer.Put(CheckedCount(static_cast<std::uint64_t>(model.num_feature), "features"));
  writer.Put(CheckedCount(static_cast<std::uint64_t>(model.num_target), "targets"));
  writer.Put(CheckedCount(static_cast<std::uint64_t>(max_num_class), "classes"));
  writer.Put(CheckedCount(tables.trees.size(), "trees"));
  writer.Put(CheckedCount(tables.nodes.size(), "nodes"));
  writer.Put(CheckedCount(tables.values.size(), "values"));
  writer.Put(CheckedCount(tables.categories.size(), "categories"));
  writer.Put(static_cast<std::uint32_t>(model.leaf_vector_shape[0]));
  writer.Put(static_cast<std::uint32_t>(model.leaf_vector_shape[1]));
  writer.Put(model.sigmoid_alpha);
  writer.Put(model.ratio_c);
  writer.Put(static_cast<std::uint64_t>(0));
  for (std::int32_t target = 0; target < model.num_target; ++target) {
    writer.Put(static_cast<std::uint32_t>(model.num_class[target]));
  }
  writer.PadToAlignment();
  for (std::size_t index = 0; index < model.base_scores.Size(); ++index) {
    writer.Put(model.base_scores[index]);
  }
  for (TreeRecord const& tree : tables.trees) {
    writer.Put(tree.target);
    writer.Put(tree.class_index);
    writer.Put(tree.first_node);
    writer.Put(tree.node_count);
  }
  for (NodeRecord const& node : tables.nodes) {
    writer.Put(node.kind);
    writer.Put(node.comparison);
    writer.Put(node.default_left);
    writer.Put(node.category_list_right_child);
    writer.Put(node.split_feature);
    writer.Put(node.left);
    writer.Put(node.right);
    writer.Put(node.value_index);
    writer.Put(node.count);
    writer.Put(node.category_start);
  }
  writer.PadToAlignment();
  for (ElementT const value : tables.values) {
    writer.Put(value);
  }
  writer.PadToAlignment();
  for (std::uint32_t const category : tables.categories) {
    writer.Put(category);
  }
  writer.PadToAlignment();
  return writer.Take();
}

}  // namespace

std::vector<std::uint8_t> WriteMicroTreeFile(Model const& model) {
  std::uint16_t const probe = 1;
  std::uint8_t first_byte;
  std::memcpy(&first_byte, &probe, 1);
  if (first_byte != 1) {
    throw std::runtime_error("micro tree files are written only on little-endian machines");
  }
  static_assert(static_cast<int>(Operator::kEQ) == 1 && static_cast<int>(Operator::kGE) == 5,
      "the micro tree file's operator codes are the library's");
  return std::visit([&](auto const& preset) { return Write(model, preset); }, model.variant_);
}

}  // namespace anet_trees
