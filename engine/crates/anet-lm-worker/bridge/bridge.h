// The C interface between the Intel language-model worker and the engine/lm runtime (specs/0100,
// specs/0108): a pipeline built from model and tokenizer bytes in memory, asked one chat answer or
// one prompt count at a time.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    ANET_LM_OK = 0,
    // The request or the model is at fault; the worker stays usable.
    ANET_LM_REFUSED = 1,
    // The runtime failed.
    ANET_LM_FAILED = 2,
};

enum {
    ANET_LM_END_FINISHED = 0,
    ANET_LM_END_MAX_TOKENS = 1,
    ANET_LM_END_ABORTED = 2,
};

typedef struct anet_lm_model anet_lm_model;

typedef struct {
    const void *bytes;
    size_t size;
} anet_lm_bytes;

typedef struct {
    uint32_t max_tokens;
    float temperature;
    // A negative top_p or a zero top_k leaves the model's own default.
    float top_p;
    uint32_t top_k;
    int has_seed;
    uint32_t seed;
} anet_lm_settings;

// Returns 0 to go on, anything else to stop the answer.
typedef int (*anet_lm_piece_fn)(void *context, const char *text, size_t length);
typedef void (*anet_lm_prompted_fn)(void *context, uint32_t prompt_tokens);

// The devices the runtime lists, as a JSON array of names; free with anet_lm_free.
int anet_lm_devices(char **devices_json, char *message, size_t message_size);

// The version of this machine's NPU driver, as the runtime's NPU plugin reads it.
int anet_lm_npu_driver_version(uint32_t *version, char *message, size_t message_size);

// On the NPU, `npu_blob_path` and `npu_weights_path` name the compiled blob and the weights it was
// compiled from (the sealed copies' /proc/self/fd names); both are NULL on other devices.
int anet_lm_open(anet_lm_bytes model_xml, anet_lm_bytes weights, anet_lm_bytes tokenizer_xml,
                 anet_lm_bytes tokenizer_weights, anet_lm_bytes detokenizer_xml,
                 anet_lm_bytes detokenizer_weights, const char *device, uint32_t threads,
                 uint32_t prompt_token_limit, const char *npu_blob_path,
                 const char *npu_weights_path, anet_lm_model **model, char *message,
                 size_t message_size);

// `messages_json` is a JSON array of chat messages; `extra_context_json` a JSON object the chat
// template reads, such as {"enable_thinking": false}; `tools_json` a JSON array of tool definitions
// (empty for none); `json_schema` the schema the answer must match, or NULL.
int anet_lm_generate(anet_lm_model *model, const char *messages_json,
                     const char *extra_context_json, const char *tools_json,
                     const char *json_schema, const anet_lm_settings *settings,
                     const int64_t *stop_tokens, size_t stop_token_count,
                     anet_lm_prompted_fn on_prompted, anet_lm_piece_fn on_piece, void *context,
                     uint32_t *generated_tokens, int *end, char *message, size_t message_size);

// The token count of the prompt the chat template renders, without generating.
int anet_lm_count(anet_lm_model *model, const char *messages_json, const char *extra_context_json,
                  const char *tools_json, uint32_t *prompt_tokens, char *message,
                  size_t message_size);

void anet_lm_close(anet_lm_model *model);
void anet_lm_free(char *text);

#ifdef __cplusplus
}
#endif
