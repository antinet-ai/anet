/* The language-model runtime's smoke test (specs/0083 LMI-4): load a GGUF language model on the
 * CPU through the renamed C API, ask one question, and fail unless the answer is non-empty text. */
#include <stdio.h>
#include <stdlib.h>

#include "anet_lm/c/generation_config.h"
#include "anet_lm/c/llm_pipeline.h"

static int fail(const char* step, ov_status_e status) {
  fprintf(stderr, "smoke: %s failed with status %d: %s\n", step, (int)status, ov_get_last_err_msg());
  return 1;
}

int main(int argc, char** argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: answer <model.gguf>\n");
    return 2;
  }
  anet_lm_llm_pipeline* pipeline = NULL;
  /* The arm64 CPU plugin cannot create the matrix-multiply primitive at its default f16 inference
   * precision ("unsupported isa", measured 2026-11-22 on Linux arm64 under Docker on Apple M4),
   * so the smoke test runs in f32 with dynamic quantization off, which every CPU supports. */
  ov_status_e status = anet_lm_llm_pipeline_create(argv[1], "CPU", 6, &pipeline,
                                                   "INFERENCE_PRECISION_HINT", "f32",
                                                   "KV_CACHE_PRECISION", "f32",
                                                   "DYNAMIC_QUANTIZATION_GROUP_SIZE", "0");
  if (status != OK) {
    return fail("loading the model", status);
  }
  anet_lm_generation_config* config = NULL;
  if ((status = anet_lm_generation_config_create(&config)) != OK) {
    return fail("creating the generation settings", status);
  }
  if ((status = anet_lm_generation_config_set_max_new_tokens(config, 48)) != OK) {
    return fail("setting the answer length", status);
  }
  anet_lm_decoded_results* results = NULL;
  status = anet_lm_llm_pipeline_generate(pipeline, "What is the capital of France? Answer in one word.",
                                         config, NULL, &results);
  if (status != OK) {
    return fail("generating", status);
  }
  size_t size = 0;
  if ((status = anet_lm_decoded_results_get_string(results, NULL, &size)) != OK) {
    return fail("reading the answer's length", status);
  }
  char* answer = malloc(size);
  if (answer == NULL) {
    fprintf(stderr, "smoke: no memory for the answer\n");
    return 1;
  }
  if ((status = anet_lm_decoded_results_get_string(results, answer, &size)) != OK) {
    return fail("reading the answer", status);
  }
  printf("answer: %s\n", answer);
  const int empty = size <= 1;
  free(answer);
  anet_lm_decoded_results_free(results);
  anet_lm_generation_config_free(config);
  anet_lm_llm_pipeline_free(pipeline);
  if (empty) {
    fprintf(stderr, "smoke: the answer is empty\n");
    return 1;
  }
  return 0;
}
