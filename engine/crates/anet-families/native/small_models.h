#pragma once

// Small models with random weights, one for each architecture the runtime's own test has settings
// for (specs/0192, FAM-7).

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "wrapper_utils.h"

#ifdef __cplusplus
extern "C" {
#endif

// What a small model gets in place of the vocabulary, the template and the context length of the
// runtime's test, which no conversation can be held with. The tokens are those of a
// sentence-piece vocabulary.
struct anet_small_model_words {
    const char * const * tokens;
    const int32_t * token_types;
    size_t n_tokens;
    uint32_t bos_token;
    uint32_t eos_token;
    const char * chat_template;
    uint32_t context_length;
};

enum anet_small_model_experts {
    // The architecture has no layers with experts.
    ANET_SMALL_MODEL_EXPERTS_NEVER = 0,
    // It can be written with them and without.
    ANET_SMALL_MODEL_EXPERTS_EITHER = 1,
    // It can only be written with them.
    ANET_SMALL_MODEL_EXPERTS_ALWAYS = 2,
};

// The architectures a small model can be written for; returns how many there are and copies at
// most capacity names, which live as long as the program.
size_t anet_small_model_architectures(const char ** out_names, size_t capacity);

// Whether a small model of the architecture has experts. An unknown name has none.
enum anet_small_model_experts anet_small_model_experts_of(const char * architecture);

// Writes a model of the architecture to path, its weights drawn from a normal distribution of
// the given spread and seed. With all_experts every expert is used for every token, so that
// rounding cannot change which ones are. On failure out_error names the reason; free it with
// lm_ext_string_free.
enum lm_ext_status anet_small_model_write(
    const char * architecture,
    bool with_experts,
    bool all_experts,
    uint64_t seed,
    float spread,
    const struct anet_small_model_words * words,
    const char * path,
    char ** out_error);

#ifdef __cplusplus
}
#endif
