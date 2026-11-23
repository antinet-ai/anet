/* The C interface the card worker calls (specs/0088, Design): the card runtime's C++ inference
 * API, which loads a compiled model from a buffer, behind five calls. Every call that can fail
 * returns one of the codes below and writes a NUL-terminated message into `message`. Strings the
 * bridge hands out are freed with anet_card_free_string. */
#ifndef ANET_NPU_CARD_BRIDGE_H
#define ANET_NPU_CARD_BRIDGE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

enum anet_card_code {
    ANET_CARD_OK = 0,
    ANET_CARD_NOT_A_COMPILED_MODEL = 1,
    ANET_CARD_NO_CARD = 2,
    ANET_CARD_WRONG_ARCHITECTURE = 3,
    ANET_CARD_RUNTIME_ERROR = 4,
};

typedef struct anet_card_model anet_card_model;

/* The architecture of each card present, as a JSON array of strings. */
int anet_card_scan(char **cards_json, char *message, size_t message_size);

/* Parses a compiled model without a card: a JSON object with `compiled_for` (architectures),
 * `inputs` and `outputs` (each stream's `name`, `shape`, `elements` and `native` type). */
int anet_card_describe(const void *bytes, size_t size, char **description_json, char *message,
                       size_t message_size);

/* Configures the model on the first card; `card_json` receives that card's architecture as a
 * JSON string. The runtime copies the bytes. */
int anet_card_open(const void *bytes, size_t size, anet_card_model **model, char **card_json,
                   char *message, size_t message_size);

/* One frame: float32 buffers named by stream, with their sizes in bytes. Every stream of the
 * model must be given once, each buffer holding exactly one frame of the configured model. */
int anet_card_run(anet_card_model *model, const char *const *input_names,
                  const float *const *inputs, const size_t *input_bytes, size_t input_count,
                  const char *const *output_names, float *const *outputs,
                  const size_t *output_bytes, size_t output_count, char *message,
                  size_t message_size);

void anet_card_close(anet_card_model *model);

void anet_card_free_string(char *string);

#ifdef __cplusplus
}
#endif

#endif
