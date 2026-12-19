// What the language and the vision-language bridge share on runtime line 5 (specs/0092,
// specs/0096): the runtime's status as a bridge error, a view of the model's memory, and the
// generation settings as the runtime takes them.
#ifndef ANET_NPU_CARD_LANGUAGE_HELPERS_HPP
#define ANET_NPU_CARD_LANGUAGE_HELPERS_HPP

#include "bridge.h"
#include "helpers.hpp"

#include "anet_accel/buffer.hpp"
#include "anet_accel/generative/llm/llm.hpp"

#include <string>

namespace anet_card {

inline anet_accel_rt::MemoryView view_of(const void *bytes, size_t size) {
    // The runtime takes a non-const view and only reads through it.
    return anet_accel_rt::MemoryView(const_cast<void *>(bytes), size);
}

inline int status_failed(anet_accel_status status, const std::string &what, char *message,
                  size_t message_size) {
    int code = ANET_CARD_RUNTIME_ERROR;
    if (status == ANET_ACCEL_INVALID_ARGUMENT) {
        code = ANET_CARD_INVALID_INPUT;
    } else if (status == ANET_ACCEL_HEF_NOT_COMPATIBLE_WITH_DEVICE) {
        code = ANET_CARD_WRONG_ARCHITECTURE;
    }
    return fail(code, message, message_size, what + ": " + status_text(status));
}

inline int settings_into(anet_accel_rt::generative::LLMGeneratorParams &params, const anet_card_generation_settings *settings,
                  char *message, size_t message_size) {
    bool sample = settings->temperature > 0.0f;
    anet_accel_status status = params.set_do_sample(sample);
    if (status == ANET_ACCEL_SUCCESS && sample) {
        status = params.set_temperature(settings->temperature);
    }
    if (status == ANET_ACCEL_SUCCESS && settings->has_top_p != 0) {
        status = params.set_top_p(settings->top_p);
    }
    if (status == ANET_ACCEL_SUCCESS && settings->has_top_k != 0) {
        status = params.set_top_k(settings->top_k);
    }
    if (status == ANET_ACCEL_SUCCESS) {
        status = params.set_max_generated_tokens(settings->max_tokens);
    }
    if (status == ANET_ACCEL_SUCCESS && settings->has_seed != 0) {
        status = params.set_seed(settings->seed);
    }
    if (status != ANET_ACCEL_SUCCESS) {
        return status_failed(status, "the generation settings", message, message_size);
    }
    return ANET_CARD_OK;
}

} // namespace anet_card

#endif
