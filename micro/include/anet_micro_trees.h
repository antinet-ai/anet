#ifndef ANET_MICRO_TREES_H
#define ANET_MICRO_TREES_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Tree ensembles on a microcontroller (specs/0112, ES3-16). anet-trees writes a micro tree file
 * from a .trees model on the build machine; anet_micro_trees_load checks the whole file, and
 * anet_micro_trees_predict repeats the tree library's predictor: missing inputs (NaN) take the
 * default child, categorical nodes test their category list, numerical nodes compare in the
 * model's element type, leaves add into their target and class, then tree averaging, the base
 * scores (double) and the model's post-processor.
 *
 * The file is little-endian and read in place, so it must stay valid and unmoved while loaded:
 *
 *   header (64 bytes)
 *     0  magic "ANMT"          4  version (u16) = 1    6  element bits (u8) 32 or 64
 *     7  average tree output (u8)                       8  post-processor (u8)  9..11 zero
 *    12  features   16  targets   20  max classes   24  trees   28  nodes   32  values
 *    36  categories 40  leaf vector rows   44  leaf vector columns (all u32)
 *    48  sigmoid alpha (f32)   52  ratio c (f32)   56..63 zero
 *   classes per target         u32 x targets, padded with zero to 8 bytes
 *   base scores                f64 x targets x max classes
 *   trees                      16 bytes each: target (i32, -1 for all), class (i32, -1 for all),
 *                              first node (u32), node count (u32)
 *   nodes                      28 bytes each: kind (u8), operator (u8), default left (u8),
 *                              category list names the right child (u8), split feature (u32),
 *                              left (u32), right (u32), value index (u32), count (u32),
 *                              category start (u32); children are indices inside the tree and
 *                              always after their parent; padded with zero to 8 bytes
 *   values                     element x values: thresholds and leaf outputs
 *   categories                 u32 x categories, padded with zero to 8 bytes
 */

#define ANET_MICRO_TREES_HEADER_BYTES 64
#define ANET_MICRO_TREES_TREE_BYTES 16
#define ANET_MICRO_TREES_NODE_BYTES 28
#define ANET_MICRO_TREES_MAX_DEPTH 64
#define ANET_MICRO_TREES_ALIGNMENT 8

typedef enum anet_micro_trees_node_kind {
  ANET_MICRO_TREES_NODE_NUMERICAL = 0,
  ANET_MICRO_TREES_NODE_CATEGORICAL = 1,
  ANET_MICRO_TREES_NODE_LEAF_VALUE = 2,
  ANET_MICRO_TREES_NODE_LEAF_VECTOR = 3
} anet_micro_trees_node_kind;

/* The tree library's operator codes. */
typedef enum anet_micro_trees_operator {
  ANET_MICRO_TREES_OPERATOR_EQ = 1,
  ANET_MICRO_TREES_OPERATOR_LT = 2,
  ANET_MICRO_TREES_OPERATOR_LE = 3,
  ANET_MICRO_TREES_OPERATOR_GT = 4,
  ANET_MICRO_TREES_OPERATOR_GE = 5
} anet_micro_trees_operator;

typedef enum anet_micro_trees_postprocessor {
  ANET_MICRO_TREES_POSTPROCESSOR_IDENTITY = 0,
  ANET_MICRO_TREES_POSTPROCESSOR_SIGNED_SQUARE = 1,
  ANET_MICRO_TREES_POSTPROCESSOR_HINGE = 2,
  ANET_MICRO_TREES_POSTPROCESSOR_SIGMOID = 3,
  ANET_MICRO_TREES_POSTPROCESSOR_EXPONENTIAL = 4,
  ANET_MICRO_TREES_POSTPROCESSOR_EXPONENTIAL_STANDARD_RATIO = 5,
  ANET_MICRO_TREES_POSTPROCESSOR_LOGARITHM_ONE_PLUS_EXP = 6,
  ANET_MICRO_TREES_POSTPROCESSOR_IDENTITY_MULTICLASS = 7,
  ANET_MICRO_TREES_POSTPROCESSOR_SOFTMAX = 8,
  ANET_MICRO_TREES_POSTPROCESSOR_MULTICLASS_OVA = 9
} anet_micro_trees_postprocessor;

typedef enum anet_micro_trees_status {
  ANET_MICRO_TREES_OK = 0,
  ANET_MICRO_TREES_ERROR_ARGUMENT = 1,
  ANET_MICRO_TREES_ERROR_FILE_INVALID = 2,
  ANET_MICRO_TREES_ERROR_SIZE_MISMATCH = 3
} anet_micro_trees_status;

/* A checked file. Every field is read from the header; the pointers point into the file. */
typedef struct anet_micro_trees_model {
  const uint8_t* file;
  size_t file_size;
  uint32_t element_bits;
  uint32_t average_tree_output;
  uint32_t postprocessor;
  uint32_t feature_count;
  uint32_t target_count;
  uint32_t max_class_count;
  uint32_t tree_count;
  uint32_t node_count;
  uint32_t value_count;
  uint32_t category_count;
  uint32_t leaf_vector_rows;
  uint32_t leaf_vector_columns;
  float sigmoid_alpha;
  float ratio_c;
  const uint8_t* classes_per_target;
  const uint8_t* base_scores;
  const uint8_t* trees;
  const uint8_t* nodes;
  const uint8_t* values;
  const uint8_t* categories;
} anet_micro_trees_model;

/* Checks the whole file before anything else reads it. On refusal, reason (which may be null)
 * receives a static text naming the check that failed. file must be aligned to
 * ANET_MICRO_TREES_ALIGNMENT. */
anet_micro_trees_status anet_micro_trees_load(const uint8_t* file, size_t file_size,
                                              anet_micro_trees_model* model,
                                              const char** reason);

/* The number of outputs one row gives: targets x max classes. */
size_t anet_micro_trees_output_count(const anet_micro_trees_model* model);

/* Predicts one row of feature_count inputs into anet_micro_trees_output_count outputs, in the
 * model's element type: float for 32-bit models, double for 64-bit ones. raw_sums, which may be
 * null, receives the outputs before the post-processor. */
anet_micro_trees_status anet_micro_trees_predict_f32(const anet_micro_trees_model* model,
                                                     const float* input, size_t input_count,
                                                     float* output, size_t output_count,
                                                     float* raw_sums);
anet_micro_trees_status anet_micro_trees_predict_f64(const anet_micro_trees_model* model,
                                                     const double* input, size_t input_count,
                                                     double* output, size_t output_count,
                                                     double* raw_sums);

#ifdef __cplusplus
}
#endif

#endif
