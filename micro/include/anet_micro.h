#ifndef ANET_MICRO_H
#define ANET_MICRO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* A loaded model lives inside the arena its caller passes to anet_micro_load. The model bytes
 * and the arena must stay valid and unmoved until anet_micro_unload returns. No function
 * allocates from the heap, and none may be called on the same model from two threads at once. */

typedef enum anet_micro_status {
  ANET_MICRO_OK = 0,
  ANET_MICRO_ERROR_ARGUMENT = 1,
  ANET_MICRO_ERROR_MODEL_INVALID = 2,
  ANET_MICRO_ERROR_OPERATOR_UNAVAILABLE = 3,
  ANET_MICRO_ERROR_ARENA_TOO_SMALL = 4,
  ANET_MICRO_ERROR_TENSOR_MISMATCH = 5,
  ANET_MICRO_ERROR_INVOKE_FAILED = 6
} anet_micro_status;

typedef enum anet_micro_type {
  ANET_MICRO_TYPE_FLOAT32 = 1,
  ANET_MICRO_TYPE_INT32 = 2,
  ANET_MICRO_TYPE_UINT8 = 3,
  ANET_MICRO_TYPE_INT64 = 4,
  ANET_MICRO_TYPE_BOOL = 5,
  ANET_MICRO_TYPE_INT16 = 6,
  ANET_MICRO_TYPE_INT8 = 7,
  ANET_MICRO_TYPE_FLOAT16 = 8,
  ANET_MICRO_TYPE_OTHER = 255
} anet_micro_type;

#define ANET_MICRO_DIGEST_BYTES 32
#define ANET_MICRO_MAX_DIMENSIONS 6
#define ANET_MICRO_MODEL_ALIGNMENT 16
#define ANET_MICRO_OPERATOR_NAME_BYTES 32

typedef struct anet_micro_digest {
  uint8_t bytes[ANET_MICRO_DIGEST_BYTES];
} anet_micro_digest;

/* What a refused load lacked. operator_code is the model's builtin operator code (32 for a
 * custom operator) and operator_name its name, a built-in's as the schema spells it;
 * missing_arena_bytes is the shortfall the runtime saw, so the arena needs at least that many
 * more bytes. Unused fields are zero. */
typedef struct anet_micro_failure {
  int32_t operator_code;
  char operator_name[ANET_MICRO_OPERATOR_NAME_BYTES];
  size_t missing_arena_bytes;
} anet_micro_failure;

/* Per-tensor quantization: real value = scale * (stored value - zero_point). A tensor without
 * per-tensor quantization has scale 0 and zero_point 0. */
typedef struct anet_micro_tensor_info {
  anet_micro_type type;
  size_t byte_size;
  uint32_t dimension_count;
  int32_t dimensions[ANET_MICRO_MAX_DIMENSIONS];
  float scale;
  int32_t zero_point;
} anet_micro_tensor_info;

typedef struct anet_micro_model anet_micro_model;

/* Checks the model, places the model's state at the start of the arena and gives the rest to
 * the runtime. model_bytes must be aligned to ANET_MICRO_MODEL_ALIGNMENT. failure may be null;
 * when it is not, it is cleared and filled on refusal. */
anet_micro_status anet_micro_load(const uint8_t* model_bytes, size_t model_size,
                                  uint8_t* arena, size_t arena_size, anet_micro_model** model,
                                  anet_micro_failure* failure);

anet_micro_status anet_micro_unload(anet_micro_model* model);

anet_micro_status anet_micro_model_digest(const anet_micro_model* model,
                                          anet_micro_digest* digest);

/* The arena bytes the loaded model uses, so firmware can size its arena. */
anet_micro_status anet_micro_arena_used_bytes(const anet_micro_model* model, size_t* used_bytes);

anet_micro_status anet_micro_input_count(const anet_micro_model* model, size_t* count);
anet_micro_status anet_micro_output_count(const anet_micro_model* model, size_t* count);
anet_micro_status anet_micro_input_info(const anet_micro_model* model, size_t index,
                                        anet_micro_tensor_info* info);
anet_micro_status anet_micro_output_info(const anet_micro_model* model, size_t index,
                                         anet_micro_tensor_info* info);

/* Copies exactly the tensor's bytes; type and size must match the tensor, and every byte of a
 * bool input must be 0 or 1. */
anet_micro_status anet_micro_write_input(anet_micro_model* model, size_t index,
                                         anet_micro_type type, const void* data, size_t size);
anet_micro_status anet_micro_read_output(const anet_micro_model* model, size_t index,
                                         anet_micro_type type, void* data, size_t size);

/* Runs the model once. On success model_digest receives the digest of the model that ran. */
anet_micro_status anet_micro_invoke(anet_micro_model* model, anet_micro_digest* model_digest);

#define ANET_MICRO_OPERATOR_LIST_DIGEST_BYTES 32

/* The operator list the image was built with (micro/operators/, specs/0133 BDG-2): its name and
 * the SHA-256 of its file. A model needing an operator outside it is refused at load, naming it. */
const char* anet_micro_operator_list_name(void);
const uint8_t* anet_micro_operator_list_digest(void);

#ifdef __cplusplus
}
#endif

#endif
