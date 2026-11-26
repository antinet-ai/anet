// Tree ensembles on the micro tier (specs/0112, ES3-16 and ES3-17): the specs/0081 fixtures give
// anet-trees' answers bit for bit on the host, and every check of the loader refuses the file
// that breaks it.
#include <cmath>
#include <cstring>

#include "anet_micro_trees.h"
#include "check.h"
#include "test_list.h"
#include "trees/tree_fixtures.h"

namespace anet_micro_test {
namespace {

constexpr size_t kMaxOutputs = 16;
constexpr size_t kMaxFeatures = 32;

// The board's exp, exp2 and log1p need not round as the host's do, so after the post-processor a
// device answer may differ by a few units in the last place (ES3-17); before it, it may not.
#if defined(ANET_MICRO_DEVICE)
constexpr uint64_t kAllowedUnitsInTheLastPlace = 4;
#else
constexpr uint64_t kAllowedUnitsInTheLastPlace = 0;
#endif

uint64_t UnitsApart(uint64_t left_bits, uint64_t right_bits, uint32_t precision_bits) {
  if (left_bits == right_bits) {
    return 0;
  }
  // Ordered integers for floats of one sign; different signs are far apart unless both are zero.
  const uint64_t sign = precision_bits == 32 ? (uint64_t{1} << 31) : (uint64_t{1} << 63);
  if ((left_bits & sign) != (right_bits & sign)) {
    return UINT64_MAX;
  }
  return left_bits > right_bits ? left_bits - right_bits : right_bits - left_bits;
}

template <typename T>
uint64_t BitsOf(T value) {
  if constexpr (sizeof(T) == sizeof(float)) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
  } else {
    uint64_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
  }
}

template <typename T>
T ValueOf(uint64_t bits) {
  T value;
  if constexpr (sizeof(T) == sizeof(float)) {
    const uint32_t narrow = static_cast<uint32_t>(bits);
    std::memcpy(&value, &narrow, sizeof(value));
  } else {
    std::memcpy(&value, &bits, sizeof(value));
  }
  return value;
}

anet_micro_trees_status PredictRow(const anet_micro_trees_model& model, const float* input,
                                   float* output, float* raw, size_t outputs) {
  return anet_micro_trees_predict_f32(&model, input, model.feature_count, output, outputs, raw);
}

anet_micro_trees_status PredictRow(const anet_micro_trees_model& model, const double* input,
                                   double* output, double* raw, size_t outputs) {
  return anet_micro_trees_predict_f64(&model, input, model.feature_count, output, outputs, raw);
}

template <typename T>
bool FixtureAnswersAsTheEngine(const TreeFixture& fixture) {
  anet_micro_trees_model model;
  const char* reason = nullptr;
  if (anet_micro_trees_load(fixture.file, *fixture.file_size, &model, &reason) !=
      ANET_MICRO_TREES_OK) {
    Print("    %s refused: %s\n", fixture.name, reason);
    return false;
  }
  const size_t outputs = anet_micro_trees_output_count(&model);
  if (outputs != fixture.outputs_per_row || outputs > kMaxOutputs ||
      model.feature_count != fixture.feature_count || model.feature_count > kMaxFeatures) {
    Print("    %s has another shape than its fixture\n", fixture.name);
    return false;
  }
  uint64_t worst_units = 0;
  for (uint64_t row = 0; row < fixture.rows; ++row) {
    T input[kMaxFeatures];
    for (uint32_t feature = 0; feature < model.feature_count; ++feature) {
      input[feature] = ValueOf<T>(fixture.input[row * model.feature_count + feature]);
    }
    T output[kMaxOutputs];
    T raw[kMaxOutputs];
    if (PredictRow(model, input, output, raw, outputs) != ANET_MICRO_TREES_OK) {
      Print("    %s row %u did not predict\n", fixture.name, static_cast<unsigned>(row));
      return false;
    }
    for (size_t index = 0; index < outputs; ++index) {
      const uint64_t at = row * outputs + index;
      if (BitsOf(raw[index]) != fixture.raw[at]) {
        Print("    %s row %u sum %u differs before the post-processor\n", fixture.name,
              static_cast<unsigned>(row), static_cast<unsigned>(index));
        return false;
      }
      const uint64_t units =
          UnitsApart(BitsOf(output[index]), fixture.output[at], fixture.precision_bits);
      if (units > worst_units) {
        worst_units = units;
      }
    }
  }
  if (worst_units > kAllowedUnitsInTheLastPlace) {
    Print("    %s answers %llu units in the last place from anet-trees\n", fixture.name,
          static_cast<unsigned long long>(worst_units));
    return false;
  }
  return true;
}

// One-tree files built in the test, so each check can be broken on its own; the deepest needs
// 3,776 bytes.
alignas(8) uint8_t built_file[4096];

void PutU32(uint8_t* at, uint32_t value) { std::memcpy(at, &value, sizeof(value)); }

// Two features, one target, one class, 32-bit: node 0 splits feature 0 at 0.5, node 1 is a leaf,
// node 2 splits feature 1 on categories {3}, nodes 3 and 4 are leaves. Values: threshold, then
// three leaves. One category.
size_t BuildFile() {
  std::memset(built_file, 0, sizeof(built_file));
  uint8_t* file = built_file;
  std::memcpy(file, "ANMT", 4);
  file[4] = 1;
  file[6] = 32;
  PutU32(file + 12, 2);
  PutU32(file + 16, 1);
  PutU32(file + 20, 1);
  PutU32(file + 24, 1);
  PutU32(file + 28, 5);
  PutU32(file + 32, 4);
  PutU32(file + 36, 1);
  PutU32(file + 40, 1);
  PutU32(file + 44, 1);
  const float one = 1.0f;
  std::memcpy(file + 48, &one, 4);
  std::memcpy(file + 52, &one, 4);
  size_t at = 64;
  PutU32(file + at, 1);
  at += 8;
  at += 8;  // Base score 0.
  PutU32(file + at, 0);
  PutU32(file + at + 4, 0);
  PutU32(file + at + 8, 0);
  PutU32(file + at + 12, 5);
  at += 16;
  struct NodeFields {
    uint8_t kind, comparison;
    uint32_t split, left, right, value, count, category;
  };
  const NodeFields nodes[5] = {{0, 2, 0, 1, 2, 0, 0, 0}, {2, 0, 0, 0, 0, 1, 1, 0},
                               {1, 0, 1, 3, 4, 0, 1, 0}, {2, 0, 0, 0, 0, 2, 1, 0},
                               {2, 0, 0, 0, 0, 3, 1, 0}};
  for (const NodeFields& node : nodes) {
    file[at] = node.kind;
    file[at + 1] = node.comparison;
    PutU32(file + at + 4, node.split);
    PutU32(file + at + 8, node.left);
    PutU32(file + at + 12, node.right);
    PutU32(file + at + 16, node.value);
    PutU32(file + at + 20, node.count);
    PutU32(file + at + 24, node.category);
    at += 28;
  }
  at += 4;  // Node padding to 8 bytes.
  const float values[4] = {0.5f, 10.0f, 20.0f, 30.0f};
  std::memcpy(file + at, values, sizeof(values));
  at += sizeof(values);
  PutU32(file + at, 3);
  at += 8;
  return at;
}

constexpr size_t kNodesAt = 64 + 8 + 8 + 16;

const char* RefusalOf(size_t size) {
  anet_micro_trees_model model;
  const char* reason = nullptr;
  if (anet_micro_trees_load(built_file, size, &model, &reason) == ANET_MICRO_TREES_OK) {
    return "accepted";
  }
  return reason;
}

bool Refuses(const char* expected, size_t size) {
  const char* reason = RefusalOf(size);
  if (std::strcmp(reason, expected) != 0) {
    Print("    expected \"%s\", got \"%s\"\n", expected, reason);
    return false;
  }
  return true;
}

}  // namespace

void TreeFixturesAnswerAsAnetTrees() {
  for (size_t index = 0; index < kTreeFixtureCount; ++index) {
    const TreeFixture& fixture = kTreeFixtures[index];
    const bool answered = fixture.precision_bits == 32 ? FixtureAnswersAsTheEngine<float>(fixture)
                                                       : FixtureAnswersAsTheEngine<double>(fixture);
    ANET_CHECK(answered);
  }
}

void ABuiltTreeFileLoadsAndWalksEveryBranch() {
  const size_t size = BuildFile();
  anet_micro_trees_model model;
  ANET_CHECK(anet_micro_trees_load(built_file, size, &model, nullptr) == ANET_MICRO_TREES_OK);
  float output[1];
  const float low[2] = {0.25f, 3.0f};
  ANET_CHECK(anet_micro_trees_predict_f32(&model, low, 2, output, 1, nullptr) ==
             ANET_MICRO_TREES_OK);
  ANET_CHECK(output[0] == 10.0f);
  const float in_category[2] = {0.75f, 3.0f};
  ANET_CHECK(anet_micro_trees_predict_f32(&model, in_category, 2, output, 1, nullptr) ==
             ANET_MICRO_TREES_OK);
  ANET_CHECK(output[0] == 20.0f);
  const float missing[2] = {0.75f, NAN};
  ANET_CHECK(anet_micro_trees_predict_f32(&model, missing, 2, output, 1, nullptr) ==
             ANET_MICRO_TREES_OK);
  ANET_CHECK(output[0] == 30.0f);
  double wide[1];
  const double wide_input[2] = {0.25, 3.0};
  ANET_CHECK(anet_micro_trees_predict_f64(&model, wide_input, 2, wide, 1, nullptr) ==
             ANET_MICRO_TREES_ERROR_SIZE_MISMATCH);
}

void EachTreeFileCheckRefusesItsFault() {
  size_t size = BuildFile();
  built_file[0] = 'X';
  ANET_CHECK(Refuses("the file is not a micro tree file", size));
  size = BuildFile();
  built_file[4] = 2;
  ANET_CHECK(Refuses("the micro tree file's version is not 1", size));
  size = BuildFile();
  ANET_CHECK(Refuses("the file's size disagrees with its counts", size - 8));
  size = BuildFile();
  built_file[8] = 10;
  ANET_CHECK(Refuses("the post-processor is unknown", size));
  size = BuildFile();
  PutU32(built_file + kNodesAt + 4, 2);
  ANET_CHECK(Refuses("a split feature is beyond the feature count", size));
  size = BuildFile();
  PutU32(built_file + kNodesAt + 8, 0);
  ANET_CHECK(Refuses("a child is not after its parent or is outside its tree", size));
  size = BuildFile();
  PutU32(built_file + kNodesAt + 12, 5);
  ANET_CHECK(Refuses("a child is not after its parent or is outside its tree", size));
  size = BuildFile();
  built_file[kNodesAt + 1] = 6;
  ANET_CHECK(Refuses("a node has an unknown operator", size));
  size = BuildFile();
  PutU32(built_file + kNodesAt + 28 + 16, 4);
  ANET_CHECK(Refuses("a leaf value is outside the value pool", size));
  size = BuildFile();
  PutU32(built_file + kNodesAt + 2 * 28 + 24, 1);
  ANET_CHECK(Refuses("a category list is outside the category pool", size));
  size = BuildFile();
  PutU32(built_file + 64 + 16, 1);
  ANET_CHECK(Refuses("a tree's target or class is beyond the model's counts", size));
  size = BuildFile();
  built_file[kNodesAt + 28] = 7;
  ANET_CHECK(Refuses("a node has an unknown kind", size));
  size = BuildFile();
  PutU32(built_file + kNodesAt + 2 * 28 + 8, 1);
  ANET_CHECK(Refuses("a child is not after its parent or is outside its tree", size));
}

void ATreeDeeperThanTheLimitIsRefused() {
  // A chain of 65 numerical nodes, each with its leaf, is one level too deep.
  constexpr uint32_t kSplits = ANET_MICRO_TREES_MAX_DEPTH + 1;
  constexpr uint32_t kNodes = 2 * kSplits + 1;
  const size_t nodes_bytes = (kNodes * 28 + 7) / 8 * 8;
  const size_t size = 64 + 8 + 8 + 16 + nodes_bytes + 8;
  ANET_CHECK(size <= sizeof(built_file));
  std::memset(built_file, 0, sizeof(built_file));
  std::memcpy(built_file, "ANMT", 4);
  built_file[4] = 1;
  built_file[6] = 32;
  PutU32(built_file + 12, 1);
  PutU32(built_file + 16, 1);
  PutU32(built_file + 20, 1);
  PutU32(built_file + 24, 1);
  PutU32(built_file + 28, kNodes);
  PutU32(built_file + 32, 1);
  PutU32(built_file + 40, 1);
  PutU32(built_file + 44, 1);
  PutU32(built_file + 64, 1);
  PutU32(built_file + 64 + 16 + 12, kNodes);
  for (uint32_t split = 0; split < kSplits; ++split) {
    uint8_t* node = built_file + kNodesAt + 2 * split * 28;
    node[0] = ANET_MICRO_TREES_NODE_NUMERICAL;
    node[1] = ANET_MICRO_TREES_OPERATOR_LT;
    PutU32(node + 8, 2 * split + 1);
    PutU32(node + 12, 2 * split + 2);
    uint8_t* leaf = node + 28;
    leaf[0] = ANET_MICRO_TREES_NODE_LEAF_VALUE;
    PutU32(leaf + 20, 1);
  }
  uint8_t* last = built_file + kNodesAt + (kNodes - 1) * 28;
  last[0] = ANET_MICRO_TREES_NODE_LEAF_VALUE;
  PutU32(last + 20, 1);
  ANET_CHECK(Refuses("a tree is deeper than 64", size));
}

}  // namespace anet_micro_test
