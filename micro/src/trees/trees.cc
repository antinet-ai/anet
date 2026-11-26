#include "anet_micro_trees.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

// The arithmetic below repeats engine/trees/src/predictor/predict.cc and postprocessor.cc step for
// step, in the same order and the same types, so a model answers here as anet-trees answers
// (specs/0112, ES3-16). Where those files mix float and double, so does this one.

namespace {

constexpr uint8_t kMagic[4] = {'A', 'N', 'M', 'T'};
constexpr uint16_t kVersion = 1;
// No count may exceed this, so every size below is computed without overflow in 64 bits.
constexpr uint64_t kMaxCount = uint64_t{1} << 24;

uint16_t ReadU16(const uint8_t* bytes) {
  uint16_t value;
  std::memcpy(&value, bytes, sizeof(value));
  return value;
}

uint32_t ReadU32(const uint8_t* bytes) {
  uint32_t value;
  std::memcpy(&value, bytes, sizeof(value));
  return value;
}

int32_t ReadI32(const uint8_t* bytes) {
  int32_t value;
  std::memcpy(&value, bytes, sizeof(value));
  return value;
}

float ReadF32(const uint8_t* bytes) {
  float value;
  std::memcpy(&value, bytes, sizeof(value));
  return value;
}

double ReadF64(const uint8_t* bytes) {
  double value;
  std::memcpy(&value, bytes, sizeof(value));
  return value;
}

uint64_t RoundUpToAlignment(uint64_t bytes) {
  return (bytes + ANET_MICRO_TREES_ALIGNMENT - 1) / ANET_MICRO_TREES_ALIGNMENT *
         ANET_MICRO_TREES_ALIGNMENT;
}

bool AllZero(const uint8_t* bytes, uint64_t count) {
  for (uint64_t index = 0; index < count; ++index) {
    if (bytes[index] != 0) {
      return false;
    }
  }
  return true;
}

struct Tree {
  int32_t target;
  int32_t class_index;
  uint32_t first_node;
  uint32_t node_count;
};

Tree ReadTree(const anet_micro_trees_model& model, uint32_t index) {
  const uint8_t* bytes = model.trees + uint64_t{index} * ANET_MICRO_TREES_TREE_BYTES;
  return Tree{ReadI32(bytes), ReadI32(bytes + 4), ReadU32(bytes + 8), ReadU32(bytes + 12)};
}

struct Node {
  uint8_t kind;
  uint8_t comparison;
  uint8_t default_left;
  uint8_t category_list_right_child;
  uint32_t split_feature;
  uint32_t left;
  uint32_t right;
  uint32_t value_index;
  uint32_t count;
  uint32_t category_start;
};

Node ReadNode(const anet_micro_trees_model& model, uint32_t index) {
  const uint8_t* bytes = model.nodes + uint64_t{index} * ANET_MICRO_TREES_NODE_BYTES;
  return Node{bytes[0],          bytes[1],          bytes[2],           bytes[3],
              ReadU32(bytes + 4), ReadU32(bytes + 8), ReadU32(bytes + 12), ReadU32(bytes + 16),
              ReadU32(bytes + 20), ReadU32(bytes + 24)};
}

uint32_t ClassesOfTarget(const anet_micro_trees_model& model, uint32_t target) {
  return ReadU32(model.classes_per_target + uint64_t{target} * 4);
}

// The leaf vector shape the tree library requires for a tree with this target and class.
bool LeafVectorShapeFits(const anet_micro_trees_model& model, const Tree& tree) {
  uint32_t rows = 1;
  uint32_t columns = 1;
  if (tree.target == -1) {
    rows = model.target_count;
  }
  if (tree.class_index == -1) {
    columns = model.max_class_count;
  }
  return model.leaf_vector_rows == rows && model.leaf_vector_columns == columns;
}

const char* CheckNode(const anet_micro_trees_model& model, const Tree& tree, uint32_t local,
                      const Node& node) {
  if (node.default_left > 1 || node.category_list_right_child > 1) {
    return "a node's flag is neither 0 nor 1";
  }
  switch (node.kind) {
    case ANET_MICRO_TREES_NODE_NUMERICAL:
    case ANET_MICRO_TREES_NODE_CATEGORICAL:
      if (node.split_feature >= model.feature_count) {
        return "a split feature is beyond the feature count";
      }
      if (node.left <= local || node.right <= local || node.left >= tree.node_count ||
          node.right >= tree.node_count) {
        return "a child is not after its parent or is outside its tree";
      }
      if (node.kind == ANET_MICRO_TREES_NODE_NUMERICAL) {
        if (node.comparison < ANET_MICRO_TREES_OPERATOR_EQ ||
            node.comparison > ANET_MICRO_TREES_OPERATOR_GE) {
          return "a node has an unknown operator";
        }
        if (node.value_index >= model.value_count) {
          return "a threshold is outside the value pool";
        }
        if (node.count != 0 || node.category_start != 0 || node.category_list_right_child != 0) {
          return "a numerical node carries category fields";
        }
      } else {
        if (node.comparison != 0 || node.value_index != 0) {
          return "a categorical node carries a threshold";
        }
        if (uint64_t{node.category_start} + node.count > model.category_count) {
          return "a category list is outside the category pool";
        }
      }
      return nullptr;
    case ANET_MICRO_TREES_NODE_LEAF_VALUE:
      if (tree.target < 0 || tree.class_index < 0 || model.leaf_vector_rows != 1 ||
          model.leaf_vector_columns != 1) {
        return "a single-value leaf is in a tree without one target and one class";
      }
      if (node.value_index >= model.value_count || node.count != 1) {
        return "a leaf value is outside the value pool";
      }
      break;
    case ANET_MICRO_TREES_NODE_LEAF_VECTOR:
      if (!LeafVectorShapeFits(model, tree)) {
        return "a leaf vector's shape does not fit its tree's target and class";
      }
      if (node.count != model.leaf_vector_rows * model.leaf_vector_columns ||
          uint64_t{node.value_index} + node.count > model.value_count) {
        return "a leaf vector is outside the value pool";
      }
      break;
    default:
      return "a node has an unknown kind";
  }
  if (node.comparison != 0 || node.default_left != 0 || node.category_list_right_child != 0 ||
      node.split_feature != 0 || node.left != 0 || node.right != 0 || node.category_start != 0) {
    return "a leaf carries split fields";
  }
  return nullptr;
}

// Walks every path from the root with a stack no deeper than the depth limit. Children come after
// their parents, so a walk always ends; a node reached twice means two parents, which a tree
// cannot have.
const char* CheckTreeShape(const anet_micro_trees_model& model, const Tree& tree) {
  uint32_t stack[ANET_MICRO_TREES_MAX_DEPTH + 1];
  uint32_t depths[ANET_MICRO_TREES_MAX_DEPTH + 1];
  uint32_t stack_size = 0;
  uint64_t visited = 0;
  stack[stack_size] = 0;
  depths[stack_size] = 0;
  ++stack_size;
  while (stack_size > 0) {
    --stack_size;
    const uint32_t local = stack[stack_size];
    const uint32_t depth = depths[stack_size];
    if (++visited > tree.node_count) {
      return "a node is reached by more than one path";
    }
    const Node node = ReadNode(model, tree.first_node + local);
    if (node.kind != ANET_MICRO_TREES_NODE_NUMERICAL &&
        node.kind != ANET_MICRO_TREES_NODE_CATEGORICAL) {
      continue;
    }
    if (depth + 1 > ANET_MICRO_TREES_MAX_DEPTH) {
      return "a tree is deeper than 64";
    }
    stack[stack_size] = node.left;
    depths[stack_size] = depth + 1;
    ++stack_size;
    stack[stack_size] = node.right;
    depths[stack_size] = depth + 1;
    ++stack_size;
  }
  return nullptr;
}

const char* CheckHeaderAndLayout(const uint8_t* file, size_t file_size,
                                 anet_micro_trees_model* model) {
  if (std::memcmp(file, kMagic, sizeof(kMagic)) != 0) {
    return "the file is not a micro tree file";
  }
  if (ReadU16(file + 4) != kVersion) {
    return "the micro tree file's version is not 1";
  }
  model->element_bits = file[6];
  model->average_tree_output = file[7];
  model->postprocessor = file[8];
  if (model->element_bits != 32 && model->element_bits != 64) {
    return "the element size is neither 32 nor 64 bits";
  }
  if (model->average_tree_output > 1) {
    return "the averaging flag is neither 0 nor 1";
  }
  if (model->postprocessor > ANET_MICRO_TREES_POSTPROCESSOR_MULTICLASS_OVA) {
    return "the post-processor is unknown";
  }
  if (!AllZero(file + 9, 3) || !AllZero(file + 56, 8)) {
    return "the header's reserved bytes are not zero";
  }
  model->feature_count = ReadU32(file + 12);
  model->target_count = ReadU32(file + 16);
  model->max_class_count = ReadU32(file + 20);
  model->tree_count = ReadU32(file + 24);
  model->node_count = ReadU32(file + 28);
  model->value_count = ReadU32(file + 32);
  model->category_count = ReadU32(file + 36);
  model->leaf_vector_rows = ReadU32(file + 40);
  model->leaf_vector_columns = ReadU32(file + 44);
  model->sigmoid_alpha = ReadF32(file + 48);
  model->ratio_c = ReadF32(file + 52);
  const uint32_t counts[] = {model->feature_count, model->target_count, model->max_class_count,
                             model->tree_count,    model->node_count,   model->value_count};
  for (uint32_t count : counts) {
    if (count == 0 || count > kMaxCount) {
      return "a count in the header is zero or too large";
    }
  }
  if (model->category_count > kMaxCount) {
    return "a count in the header is zero or too large";
  }
  if ((model->leaf_vector_rows != 1 && model->leaf_vector_rows != model->target_count) ||
      (model->leaf_vector_columns != 1 && model->leaf_vector_columns != model->max_class_count)) {
    return "the leaf vector shape fits neither one output nor every output";
  }
  if (uint64_t{model->target_count} * model->max_class_count > kMaxCount) {
    return "a count in the header is zero or too large";
  }

  const uint64_t element_bytes = model->element_bits / 8;
  const uint64_t classes_bytes = uint64_t{model->target_count} * 4;
  const uint64_t base_scores_bytes = uint64_t{model->target_count} * model->max_class_count * 8;
  const uint64_t trees_bytes = uint64_t{model->tree_count} * ANET_MICRO_TREES_TREE_BYTES;
  const uint64_t nodes_bytes = uint64_t{model->node_count} * ANET_MICRO_TREES_NODE_BYTES;
  const uint64_t values_bytes = uint64_t{model->value_count} * element_bytes;
  const uint64_t categories_bytes = uint64_t{model->category_count} * 4;

  uint64_t offset = ANET_MICRO_TREES_HEADER_BYTES;
  const uint64_t classes_offset = offset;
  offset += RoundUpToAlignment(classes_bytes);
  const uint64_t base_scores_offset = offset;
  offset += base_scores_bytes;
  const uint64_t trees_offset = offset;
  offset += trees_bytes;
  const uint64_t nodes_offset = offset;
  offset += RoundUpToAlignment(nodes_bytes);
  const uint64_t values_offset = offset;
  offset += RoundUpToAlignment(values_bytes);
  const uint64_t categories_offset = offset;
  offset += RoundUpToAlignment(categories_bytes);
  if (offset != file_size) {
    return "the file's size disagrees with its counts";
  }
  if (!AllZero(file + classes_offset + classes_bytes,
               RoundUpToAlignment(classes_bytes) - classes_bytes) ||
      !AllZero(file + nodes_offset + nodes_bytes, RoundUpToAlignment(nodes_bytes) - nodes_bytes) ||
      !AllZero(file + values_offset + values_bytes,
               RoundUpToAlignment(values_bytes) - values_bytes) ||
      !AllZero(file + categories_offset + categories_bytes,
               RoundUpToAlignment(categories_bytes) - categories_bytes)) {
    return "the padding between sections is not zero";
  }
  model->file = file;
  model->file_size = file_size;
  model->classes_per_target = file + classes_offset;
  model->base_scores = file + base_scores_offset;
  model->trees = file + trees_offset;
  model->nodes = file + nodes_offset;
  model->values = file + values_offset;
  model->categories = file + categories_offset;
  return nullptr;
}

const char* CheckModel(const uint8_t* file, size_t file_size, anet_micro_trees_model* model) {
  const char* refusal = CheckHeaderAndLayout(file, file_size, model);
  if (refusal != nullptr) {
    return refusal;
  }
  uint32_t largest_class_count = 0;
  for (uint32_t target = 0; target < model->target_count; ++target) {
    const uint32_t classes = ClassesOfTarget(*model, target);
    if (classes == 0 || classes > model->max_class_count) {
      return "a target's class count is zero or above the maximum";
    }
    if (classes > largest_class_count) {
      largest_class_count = classes;
    }
  }
  if (largest_class_count != model->max_class_count) {
    return "no target has the maximum class count";
  }
  uint64_t next_first_node = 0;
  for (uint32_t index = 0; index < model->tree_count; ++index) {
    const Tree tree = ReadTree(*model, index);
    if (tree.first_node != next_first_node || tree.node_count == 0 ||
        uint64_t{tree.first_node} + tree.node_count > model->node_count) {
      return "a tree's nodes are not the next ones in the node table";
    }
    next_first_node += tree.node_count;
    if (tree.target < -1 || tree.target >= static_cast<int64_t>(model->target_count) ||
        tree.class_index < -1 || tree.class_index >= static_cast<int64_t>(model->max_class_count)) {
      return "a tree's target or class is beyond the model's counts";
    }
    if (tree.target >= 0 && tree.class_index >= 0 &&
        static_cast<uint32_t>(tree.class_index) >=
            ClassesOfTarget(*model, static_cast<uint32_t>(tree.target))) {
      return "a tree's target or class is beyond the model's counts";
    }
    for (uint32_t local = 0; local < tree.node_count; ++local) {
      refusal = CheckNode(*model, tree, local, ReadNode(*model, tree.first_node + local));
      if (refusal != nullptr) {
        return refusal;
      }
    }
    refusal = CheckTreeShape(*model, tree);
    if (refusal != nullptr) {
      return refusal;
    }
  }
  if (next_first_node != model->node_count) {
    return "some nodes belong to no tree";
  }
  return nullptr;
}

template <typename T>
T ReadValue(const anet_micro_trees_model& model, uint64_t index) {
  if constexpr (sizeof(T) == sizeof(float)) {
    return ReadF32(model.values + index * sizeof(float));
  } else {
    return ReadF64(model.values + index * sizeof(double));
  }
}

template <typename T>
bool CategoryMatches(const anet_micro_trees_model& model, const Node& node, T feature_value) {
  const T max_representable_int =
      std::min(static_cast<T>(std::numeric_limits<uint32_t>::max()),
               static_cast<T>(uint64_t{1} << std::numeric_limits<T>::digits));
  if (feature_value < 0 || std::fabs(feature_value) > max_representable_int) {
    return false;
  }
  const uint32_t category = static_cast<uint32_t>(feature_value);
  for (uint32_t index = 0; index < node.count; ++index) {
    if (ReadU32(model.categories + (uint64_t{node.category_start} + index) * 4) == category) {
      return true;
    }
  }
  return false;
}

template <typename T>
uint32_t NextChild(const anet_micro_trees_model& model, const Node& node, T feature_value) {
  if (std::isnan(feature_value)) {
    return node.default_left ? node.left : node.right;
  }
  if (node.kind == ANET_MICRO_TREES_NODE_CATEGORICAL) {
    const bool matched = CategoryMatches(model, node, feature_value);
    if (node.category_list_right_child) {
      return matched ? node.right : node.left;
    }
    return matched ? node.left : node.right;
  }
  const T threshold = ReadValue<T>(model, node.value_index);
  bool condition = false;
  switch (node.comparison) {
    case ANET_MICRO_TREES_OPERATOR_EQ: condition = feature_value == threshold; break;
    case ANET_MICRO_TREES_OPERATOR_LT: condition = feature_value < threshold; break;
    case ANET_MICRO_TREES_OPERATOR_LE: condition = feature_value <= threshold; break;
    case ANET_MICRO_TREES_OPERATOR_GT: condition = feature_value > threshold; break;
    case ANET_MICRO_TREES_OPERATOR_GE: condition = feature_value >= threshold; break;
  }
  return condition ? node.left : node.right;
}

template <typename T>
void AddLeaf(const anet_micro_trees_model& model, const Tree& tree, const Node& node, T* output) {
  const uint32_t columns = model.max_class_count;
  if (node.kind == ANET_MICRO_TREES_NODE_LEAF_VALUE) {
    output[static_cast<uint32_t>(tree.target) * columns + static_cast<uint32_t>(tree.class_index)] +=
        ReadValue<T>(model, node.value_index);
    return;
  }
  // The four cases of the predictor's OutputLeafVector, kept apart because they bound the classes
  // differently: a tree with one class adds to that class for every target.
  const uint64_t leaf = node.value_index;
  if (tree.target == -1 && tree.class_index == -1) {
    for (uint32_t target = 0; target < model.target_count; ++target) {
      for (uint32_t class_index = 0; class_index < ClassesOfTarget(model, target); ++class_index) {
        output[target * columns + class_index] +=
            ReadValue<T>(model, leaf + uint64_t{target} * columns + class_index);
      }
    }
  } else if (tree.target == -1) {
    const uint32_t class_index = static_cast<uint32_t>(tree.class_index);
    for (uint32_t target = 0; target < model.target_count; ++target) {
      output[target * columns + class_index] += ReadValue<T>(model, leaf + target);
    }
  } else if (tree.class_index == -1) {
    const uint32_t target = static_cast<uint32_t>(tree.target);
    for (uint32_t class_index = 0; class_index < ClassesOfTarget(model, target); ++class_index) {
      output[target * columns + class_index] += ReadValue<T>(model, leaf + class_index);
    }
  } else {
    output[static_cast<uint32_t>(tree.target) * columns + static_cast<uint32_t>(tree.class_index)] +=
        ReadValue<T>(model, leaf);
  }
}

// The library's softmax keeps its maximum and each exponential in float and the sum in double, for
// float and double models alike; the casts spell out the conversions it makes implicitly.
template <typename T>
void Softmax(uint32_t class_count, T* row) {
  float max_margin = static_cast<float>(row[0]);
  double norm_const = 0.0;
  float t;
  for (uint32_t index = 1; index < class_count; ++index) {
    if (row[index] > max_margin) {
      max_margin = static_cast<float>(row[index]);
    }
  }
  for (uint32_t index = 0; index < class_count; ++index) {
    t = static_cast<float>(std::exp(row[index] - max_margin));
    norm_const += t;
    row[index] = t;
  }
  for (uint32_t index = 0; index < class_count; ++index) {
    row[index] /= static_cast<float>(norm_const);
  }
}

template <typename T>
void PostProcess(const anet_micro_trees_model& model, uint32_t class_count, T* row) {
  switch (model.postprocessor) {
    case ANET_MICRO_TREES_POSTPROCESSOR_IDENTITY:
    case ANET_MICRO_TREES_POSTPROCESSOR_IDENTITY_MULTICLASS:
      break;
    case ANET_MICRO_TREES_POSTPROCESSOR_SIGNED_SQUARE: {
      const T margin = *row;
      *row = std::copysign(margin * margin, margin);
      break;
    }
    case ANET_MICRO_TREES_POSTPROCESSOR_HINGE:
      *row = (*row > 0 ? T(1) : T(0));
      break;
    case ANET_MICRO_TREES_POSTPROCESSOR_SIGMOID: {
      const T value = *row;
      *row = T(1) / (T(1) + std::exp(-model.sigmoid_alpha * value));
      break;
    }
    case ANET_MICRO_TREES_POSTPROCESSOR_EXPONENTIAL:
      *row = std::exp(*row);
      break;
    case ANET_MICRO_TREES_POSTPROCESSOR_EXPONENTIAL_STANDARD_RATIO:
      *row = std::exp2(-*row / model.ratio_c);
      break;
    case ANET_MICRO_TREES_POSTPROCESSOR_LOGARITHM_ONE_PLUS_EXP:
      *row = std::log1p(std::exp(*row));
      break;
    case ANET_MICRO_TREES_POSTPROCESSOR_SOFTMAX:
      Softmax(class_count, row);
      break;
    case ANET_MICRO_TREES_POSTPROCESSOR_MULTICLASS_OVA:
      for (uint32_t index = 0; index < class_count; ++index) {
        row[index] = T(1) / (T(1) + std::exp(-model.sigmoid_alpha * row[index]));
      }
      break;
  }
}

template <typename T>
anet_micro_trees_status Predict(const anet_micro_trees_model* model, const T* input,
                                size_t input_count, T* output, size_t output_count, T* raw_sums) {
  if (model == nullptr || model->file == nullptr || input == nullptr || output == nullptr) {
    return ANET_MICRO_TREES_ERROR_ARGUMENT;
  }
  if (model->element_bits != sizeof(T) * 8 || input_count != model->feature_count ||
      output_count != anet_micro_trees_output_count(model)) {
    return ANET_MICRO_TREES_ERROR_SIZE_MISMATCH;
  }
  for (size_t index = 0; index < output_count; ++index) {
    output[index] = T{};
  }
  for (uint32_t tree_index = 0; tree_index < model->tree_count; ++tree_index) {
    const Tree tree = ReadTree(*model, tree_index);
    uint32_t local = 0;
    Node node = ReadNode(*model, tree.first_node);
    while (node.kind == ANET_MICRO_TREES_NODE_NUMERICAL ||
           node.kind == ANET_MICRO_TREES_NODE_CATEGORICAL) {
      local = NextChild(*model, node, input[node.split_feature]);
      node = ReadNode(*model, tree.first_node + local);
    }
    AddLeaf(*model, tree, node, output);
  }
  const uint32_t columns = model->max_class_count;
  if (model->average_tree_output) {
    for (uint32_t target = 0; target < model->target_count; ++target) {
      for (uint32_t class_index = 0; class_index < ClassesOfTarget(*model, target); ++class_index) {
        size_t trees_adding = 0;
        for (uint32_t tree_index = 0; tree_index < model->tree_count; ++tree_index) {
          const Tree tree = ReadTree(*model, tree_index);
          if ((tree.target < 0 || static_cast<uint32_t>(tree.target) == target) &&
              (tree.class_index < 0 || static_cast<uint32_t>(tree.class_index) == class_index)) {
            ++trees_adding;
          }
        }
        output[target * columns + class_index] /= static_cast<T>(trees_adding);
      }
    }
  }
  for (uint32_t target = 0; target < model->target_count; ++target) {
    for (uint32_t class_index = 0; class_index < ClassesOfTarget(*model, target); ++class_index) {
      // The base scores are double: the sum is taken in double and rounded to T, as the
      // library's `output += base_score` does.
      T& sum = output[target * columns + class_index];
      sum = static_cast<T>(sum + ReadF64(model->base_scores +
                                          (uint64_t{target} * columns + class_index) * 8));
    }
  }
  if (raw_sums != nullptr) {
    for (size_t index = 0; index < output_count; ++index) {
      raw_sums[index] = output[index];
    }
  }
  for (uint32_t target = 0; target < model->target_count; ++target) {
    PostProcess(*model, ClassesOfTarget(*model, target), output + uint64_t{target} * columns);
  }
  return ANET_MICRO_TREES_OK;
}

}  // namespace

extern "C" anet_micro_trees_status anet_micro_trees_load(const uint8_t* file, size_t file_size,
                                                         anet_micro_trees_model* model,
                                                         const char** reason) {
  if (reason != nullptr) {
    *reason = nullptr;
  }
  if (file == nullptr || model == nullptr) {
    return ANET_MICRO_TREES_ERROR_ARGUMENT;
  }
  std::memset(model, 0, sizeof(*model));
  const char* refusal = nullptr;
  if (reinterpret_cast<uintptr_t>(file) % ANET_MICRO_TREES_ALIGNMENT != 0) {
    refusal = "the file is not aligned to 8 bytes";
  } else if (file_size < ANET_MICRO_TREES_HEADER_BYTES) {
    refusal = "the file is shorter than its header";
  } else {
    anet_micro_trees_model checked{};
    refusal = CheckModel(file, file_size, &checked);
    if (refusal == nullptr) {
      *model = checked;
      return ANET_MICRO_TREES_OK;
    }
  }
  if (reason != nullptr) {
    *reason = refusal;
  }
  return ANET_MICRO_TREES_ERROR_FILE_INVALID;
}

extern "C" size_t anet_micro_trees_output_count(const anet_micro_trees_model* model) {
  if (model == nullptr) {
    return 0;
  }
  return size_t{model->target_count} * model->max_class_count;
}

extern "C" anet_micro_trees_status anet_micro_trees_predict_f32(
    const anet_micro_trees_model* model, const float* input, size_t input_count, float* output,
    size_t output_count, float* raw_sums) {
  return Predict(model, input, input_count, output, output_count, raw_sums);
}

extern "C" anet_micro_trees_status anet_micro_trees_predict_f64(
    const anet_micro_trees_model* model, const double* input, size_t input_count, double* output,
    size_t output_count, double* raw_sums) {
  return Predict(model, input, input_count, output, output_count, raw_sums);
}
