// The C interface between the AMD NPU language-model worker and the engine/npu-lm runtime
// (specs/0107 NAB-4, NAB-5): a model loaded from a folder of links to the sealed copies, asked one
// chat answer at a time from an empty context.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    ANET_NPU_LM_OK = 0,
    // The request or the model is at fault; the worker stays usable.
    ANET_NPU_LM_REFUSED = 1,
    // The runtime failed.
    ANET_NPU_LM_FAILED = 2,
};

enum {
    ANET_NPU_LM_END_FINISHED = 0,
    ANET_NPU_LM_END_MAX_TOKENS = 1,
    ANET_NPU_LM_END_ABORTED = 2,
};

typedef struct anet_npu_lm_model anet_npu_lm_model;

typedef struct {
    uint32_t max_tokens;
    float temperature;
    // A negative top_p or a zero top_k leaves the step out.
    float top_p;
    uint32_t top_k;
    int has_seed;
    uint32_t seed;
} anet_npu_lm_settings;

// Returns 0 to go on, anything else to stop the answer.
typedef int (*anet_npu_lm_piece_fn)(void *context, const char *text, size_t length);
typedef void (*anet_npu_lm_prompted_fn)(void *context, uint32_t prompt_tokens);

// The devices present, as a JSON array of names (["NPU"] when the NPU opens); free with
// anet_npu_lm_free.
int anet_npu_lm_devices(char **devices_json, char *message, size_t message_size);

// `model_folder` holds the model's files by the names the runtime reads; its kernels are in
// `xclbins/<folder name>/` of the working directory. `catalog_entry_json` is the model's entry in
// the runtime's catalog. Every file is read before this returns.
int anet_npu_lm_open(const char *model_folder, const char *xclbin_root,
                     const char *catalog_entry_json, uint32_t context_tokens,
                     anet_npu_lm_model **model, char *message, size_t message_size);

// `messages_json` and `tools_json` are JSON arrays; `template_settings_json` a JSON object of
// booleans, such as {"enable_thinking": false}.
int anet_npu_lm_generate(anet_npu_lm_model *model, const char *messages_json,
                         const char *tools_json, const char *template_settings_json,
                         const anet_npu_lm_settings *settings, anet_npu_lm_prompted_fn on_prompted,
                         anet_npu_lm_piece_fn on_piece, void *context, uint32_t *generated_tokens,
                         int *end, char *message, size_t message_size);

void anet_npu_lm_close(anet_npu_lm_model *model);
void anet_npu_lm_free(char *text);

#ifdef __cplusplus
}
#endif
