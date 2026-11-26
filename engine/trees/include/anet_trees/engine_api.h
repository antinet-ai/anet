/*!
 * \file engine_api.h
 * \brief The C functions the anet engine calls: load a model file from memory, check it, describe
 *        it, predict with it and free it (specs/0081). Nothing else of the library is exposed.
 */
#ifndef ANET_TREES_ENGINE_API_H_
#define ANET_TREES_ENGINE_API_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct AnetTreesEngineModel AnetTreesEngineModel;

typedef struct AnetTreesEngineShape {
  int32_t num_feature;
  int32_t num_target;
  int32_t max_num_class;
  /* 1 when thresholds, leaves, inputs and outputs are 64-bit floats, 0 for 32-bit floats. */
  uint8_t uses_f64;
  uint64_t num_tree;
} AnetTreesEngineShape;

/* Reads and checks a model file held in memory. Returns 0 and sets *model on success; otherwise
   returns 1 and writes a terminated message of at most error_capacity bytes to error. */
int anet_trees_engine_load(uint8_t const* bytes, size_t size, AnetTreesEngineModel** model,
    char* error, size_t error_capacity);

void anet_trees_engine_shape(AnetTreesEngineModel const* model, AnetTreesEngineShape* shape);

/* Default prediction (sums over trees, post-processing applied) of rows rows of num_feature
   values each, NaN meaning missing, into rows * num_target * max_num_class outputs. The element
   type must match the model's (uses_f64). Same return and error convention as load. */
int anet_trees_engine_predict_f32(AnetTreesEngineModel const* model, float const* input,
    uint64_t rows, float* output, char* error, size_t error_capacity);
int anet_trees_engine_predict_f64(AnetTreesEngineModel const* model, double const* input,
    uint64_t rows, double* output, char* error, size_t error_capacity);

/* The same rows before the post-processor (the tree sums after averaging and base scores), which
   a microcontroller's answer is checked against bit for bit (specs/0112, ES3-17). */
int anet_trees_engine_predict_raw_f32(AnetTreesEngineModel const* model, float const* input,
    uint64_t rows, float* output, char* error, size_t error_capacity);
int anet_trees_engine_predict_raw_f64(AnetTreesEngineModel const* model, double const* input,
    uint64_t rows, double* output, char* error, size_t error_capacity);

/* Writes the model as the micro tree file a microcontroller reads (specs/0112, ES3-16). With buffer
   null, *size receives the bytes the file needs; otherwise capacity must be at least that, and
   *size receives the bytes written. Same return and error convention as load. */
int anet_trees_engine_micro_file(AnetTreesEngineModel const* model, uint8_t* buffer,
    size_t capacity, size_t* size, char* error, size_t error_capacity);

void anet_trees_engine_free(AnetTreesEngineModel* model);

#ifdef __cplusplus
}
#endif

#endif  // ANET_TREES_ENGINE_API_H_
