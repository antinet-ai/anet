/*!
 * Copyright (c) 2023 by Contributors
 * \file example.c
 * \brief Test using AnetTrees as a C++ library
 */
#include <anet_trees/c_api.h>

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

#define safe_anet_trees(call)                                                                       \
  {                                                                                               \
    int err = (call);                                                                             \
    if (err == -1) {                                                                              \
      fprintf(                                                                                    \
          stderr, "%s:%d: error in %s: %s\n", __FILE__, __LINE__, #call, AnetTreesGetLastError()); \
      exit(1);                                                                                    \
    }                                                                                             \
  }

AnetTreesModelHandle BuildModel() {
  AnetTreesModelHandle model;
  AnetTreesModelBuilderHandle builder;
  char const* model_metadata
      = "{"
        "  \"threshold_type\": \"float32\","
        "  \"leaf_output_type\": \"float32\","
        "  \"metadata\": {"
        "    \"num_feature\": 2,"
        "    \"task_type\": \"kRegressor\","
        "    \"average_tree_output\": false,"
        "    \"num_target\": 1,"
        "    \"num_class\": [1],"
        "    \"leaf_vector_shape\": [1, 1]"
        "  },"
        "  \"tree_annotation\": {"
        "    \"num_tree\": 1,"
        "    \"target_id\": [0],"
        "    \"class_id\": [0]"
        "  },"
        "  \"postprocessor\": {"
        "    \"name\": \"identity\""
        "  },"
        "  \"base_scores\": [0.0]"
        "}";
  safe_anet_trees(AnetTreesGetModelBuilder(model_metadata, &builder));
  safe_anet_trees(AnetTreesModelBuilderStartTree(builder));
  safe_anet_trees(AnetTreesModelBuilderStartNode(builder, 0));
  safe_anet_trees(AnetTreesModelBuilderNumericalTest(builder, 0, 0.0, 0, "<", 1, 2));
  safe_anet_trees(AnetTreesModelBuilderEndNode(builder));
  safe_anet_trees(AnetTreesModelBuilderStartNode(builder, 1));
  safe_anet_trees(AnetTreesModelBuilderLeafScalar(builder, -1.0));
  safe_anet_trees(AnetTreesModelBuilderEndNode(builder));
  safe_anet_trees(AnetTreesModelBuilderStartNode(builder, 2));
  safe_anet_trees(AnetTreesModelBuilderLeafScalar(builder, 1.0));
  safe_anet_trees(AnetTreesModelBuilderEndNode(builder));
  safe_anet_trees(AnetTreesModelBuilderEndTree(builder));

  safe_anet_trees(AnetTreesModelBuilderCommitModel(builder, &model));

  // Clean up
  safe_anet_trees(AnetTreesDeleteModelBuilder(builder));

  return model;
}

int main() {
  AnetTreesModelHandle model = BuildModel();
  size_t num_row = 5;
  size_t num_col = 2;
  float input[10] = {-2.0f, 0.0f, -1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 2.0f, 0.0f};
  float* output;
  size_t out_result_size;

  char const* predictor_config_str
      = "{"
        "  \"predict_type\": \"default\","
        "  \"nthread\": 2"
        "}";
  AnetTreesPredictorConfigHandle predictor_config;
  safe_anet_trees(AnetTreesPredictorParseConfig(predictor_config_str, &predictor_config));

  uint64_t const* output_shape;
  uint64_t output_ndim;
  safe_anet_trees(
      AnetTreesPredictorGetOutputShape(model, num_row, predictor_config, &output_shape, &output_ndim));
  output = (float*)malloc(output_shape[0] * output_shape[1] * sizeof(float));
  safe_anet_trees(AnetTreesPredictorPredict(model, input, "float32", num_row, output, predictor_config));

  printf("ANET_TREES_VERSION = %s\n", ANET_TREES_VERSION);

  for (size_t i = 0; i < num_row; ++i) {
    printf("Input %d: [%f", (int)i, input[i * num_col]);
    for (size_t j = 1; j < num_col; ++j) {
      printf(", %f", input[i * num_col + j]);
    }
    printf("], output: %f\n", output[i]);
  }

  free(output);

  return 0;
}
