// Language models on the card (specs/0092): read from memory without a card, loaded on the card
// from that memory through the runtime's buffer loading, and asked one answer at a time on a
// cleared context. Built against runtime line 5 only, the line whose card runs language models.

#include "bridge.h"
#include "helpers.hpp"

#include "anet_accel/buffer.hpp"
#include "anet_accel/expected.hpp"
#include "anet_accel/genai/llm/llm.hpp"
#include "anet_accel/hef.hpp"
#include "anet_accel/vdevice.hpp"
#include "anet_accel_genai/constants.hpp"

#include <chrono>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

using namespace anet_accel_rt;
using namespace anet_accel_rt::genai;
using namespace anet_card;

struct anet_card_language_model {
    std::shared_ptr<VDevice> device;
    std::unique_ptr<LLM> llm;
};

namespace {

// The embedded resources a compiled language model carries, by the runtime's own names
// (its common/genai/constants.hpp, which build-npu-card-worker installs beside the headers).
const std::string &TOKENIZER_RESOURCE = genai::TOKENIZER;
const std::string &CONFIGURATION_RESOURCE = genai::ANET_ACCEL_CONFIG_JSON;

// One token waits at most this long for the card.
constexpr std::chrono::milliseconds PIECE_TIMEOUT(120000);

MemoryView view_of(const void *bytes, size_t size) {
    // The runtime takes a non-const view and only reads through it.
    return MemoryView(const_cast<void *>(bytes), size);
}

int setting_failed(anet_accel_status status, const std::string &what, char *message,
                   size_t message_size) {
    int code = status == ANET_ACCEL_INVALID_ARGUMENT ? ANET_CARD_INVALID_INPUT : ANET_CARD_RUNTIME_ERROR;
    return fail(code, message, message_size, what + ": " + status_text(status));
}

} // namespace

extern "C" int anet_card_lm_describe(const void *bytes, size_t size, char **description_json,
                                     char *message, size_t message_size) {
    const std::unordered_set<std::string> wanted = {TOKENIZER_RESOURCE, CONFIGURATION_RESOURCE};
    auto parsed = Hef::parse_hef_for_transfer(view_of(bytes, size), wanted);
    if (!parsed) {
        return fail(ANET_CARD_NOT_A_COMPILED_MODEL, message, message_size,
                    "the file is not a compiled model: " + status_text(parsed.status()));
    }
    std::string found;
    std::string missing;
    for (const auto &name : {TOKENIZER_RESOURCE, CONFIGURATION_RESOURCE}) {
        auto resource = parsed.value().local_resources_buffers.find(name);
        bool present = resource != parsed.value().local_resources_buffers.end() &&
                       resource->second != nullptr && resource->second->size() > 0;
        std::string &list = present ? found : missing;
        if (!list.empty()) {
            list += ",";
        }
        append_json_string(list, name);
    }
    if (!missing.empty()) {
        return fail(ANET_CARD_NOT_A_COMPILED_MODEL, message, message_size,
                    "the compiled model carries no " + missing +
                        ", which a language model holds; it is not a language model");
    }
    std::string out = "{\"resources\":[" + found + "],\"chunks\":" +
                      std::to_string(parsed.value().chunks.size()) +
                      ",\"bytes\":" + std::to_string(parsed.value().total_hef_size) + "}";
    *description_json = copy_out(out);
    if (*description_json == nullptr) {
        return fail(ANET_CARD_RUNTIME_ERROR, message, message_size, "out of memory");
    }
    return ANET_CARD_OK;
}

extern "C" int anet_card_lm_open(const void *bytes, size_t size, anet_card_language_model **model,
                                 char **card_json, char *message, size_t message_size) {
    auto device = VDevice::create_shared();
    if (!device) {
        return fail(ANET_CARD_NO_CARD, message, message_size,
                    "no card could be opened: " + status_text(device.status()));
    }
    auto physical = device.value()->get_physical_devices();
    if (!physical || physical.value().empty()) {
        return fail(ANET_CARD_NO_CARD, message, message_size, "the opened device holds no card");
    }
    auto architecture = physical.value().front().get().get_architecture();
    if (!architecture) {
        return fail(ANET_CARD_RUNTIME_ERROR, message, message_size,
                    "the card's architecture is unknown: " + status_text(architecture.status()));
    }
    LLMParams params;
    anet_accel_status status = params.set_model_buffer(view_of(bytes, size));
    if (status != ANET_ACCEL_SUCCESS) {
        return fail(ANET_CARD_NOT_A_COMPILED_MODEL, message, message_size,
                    "the model cannot be given: " + status_text(status));
    }
    auto llm = LLM::create(device.value(), params);
    if (!llm) {
        int code = llm.status() == ANET_ACCEL_HEF_NOT_COMPATIBLE_WITH_DEVICE
                       ? ANET_CARD_WRONG_ARCHITECTURE
                       : ANET_CARD_RUNTIME_ERROR;
        return fail(code, message, message_size,
                    "the language model does not load on the card (" +
                        architecture_name(architecture.value()) + "): " + status_text(llm.status()));
    }
    auto handle = std::make_unique<anet_card_language_model>();
    handle->device = device.release();
    handle->llm = std::make_unique<LLM>(llm.release());
    std::string card;
    append_json_string(card, architecture_name(architecture.value()));
    *card_json = copy_out(card);
    if (*card_json == nullptr) {
        return fail(ANET_CARD_RUNTIME_ERROR, message, message_size, "out of memory");
    }
    *model = handle.release();
    return ANET_CARD_OK;
}

extern "C" int anet_card_lm_generate(anet_card_language_model *model, const char *const *messages,
                                     size_t message_count, const char *template_settings_json,
                                     const anet_card_generation_settings *settings,
                                     anet_card_piece_fn on_piece, void *context, int *end,
                                     uint32_t *pieces, char *message, size_t message_size) {
    *pieces = 0;
    LLM &llm = *model->llm;
    // Each answer starts from a cleared context: the service sends the whole conversation each time.
    anet_accel_status status = llm.clear_context();
    if (status != ANET_ACCEL_SUCCESS) {
        return fail(ANET_CARD_RUNTIME_ERROR, message, message_size,
                    "the context could not be cleared: " + status_text(status));
    }
    status = llm.set_chat_template_kwargs(template_settings_json);
    if (status != ANET_ACCEL_SUCCESS) {
        return setting_failed(status, "the template settings", message, message_size);
    }
    auto params = llm.create_generator_params();
    if (!params) {
        return fail(ANET_CARD_RUNTIME_ERROR, message, message_size,
                    "the generation settings could not be read: " + status_text(params.status()));
    }
    bool sample = settings->temperature > 0.0f;
    status = params.value().set_do_sample(sample);
    if (status == ANET_ACCEL_SUCCESS && sample) {
        status = params.value().set_temperature(settings->temperature);
    }
    if (status == ANET_ACCEL_SUCCESS) {
        status = params.value().set_top_p(settings->top_p);
    }
    if (status == ANET_ACCEL_SUCCESS) {
        status = params.value().set_top_k(settings->top_k);
    }
    if (status == ANET_ACCEL_SUCCESS) {
        status = params.value().set_max_generated_tokens(settings->max_tokens);
    }
    if (status == ANET_ACCEL_SUCCESS && settings->has_seed != 0) {
        status = params.value().set_seed(settings->seed);
    }
    if (status != ANET_ACCEL_SUCCESS) {
        return setting_failed(status, "the generation settings", message, message_size);
    }
    auto generator = llm.create_generator(params.value());
    if (!generator) {
        return setting_failed(generator.status(), "the generator", message, message_size);
    }
    std::vector<std::string> prompt(messages, messages + message_count);
    status = generator.value().write(prompt);
    if (status != ANET_ACCEL_SUCCESS) {
        return setting_failed(status, "the chat messages", message, message_size);
    }
    auto completion = generator.value().generate();
    if (!completion) {
        return fail(ANET_CARD_RUNTIME_ERROR, message, message_size,
                    "the generation did not start: " + status_text(completion.status()));
    }
    while (completion.value().generation_status() == LLMGeneratorCompletion::Status::GENERATING) {
        auto piece = completion.value().read(PIECE_TIMEOUT);
        if (!piece) {
            return fail(ANET_CARD_RUNTIME_ERROR, message, message_size,
                        "the generation failed: " + status_text(piece.status()));
        }
        *pieces += 1;
        if (on_piece(context, piece.value().data(), piece.value().size()) != 0) {
            status = completion.value().abort();
            if (status != ANET_ACCEL_SUCCESS) {
                return fail(ANET_CARD_RUNTIME_ERROR, message, message_size,
                            "the generation could not be stopped: " + status_text(status));
            }
        }
    }
    switch (completion.value().generation_status()) {
    case LLMGeneratorCompletion::Status::MAX_TOKENS_REACHED: *end = ANET_CARD_END_MAX_TOKENS; break;
    case LLMGeneratorCompletion::Status::LOGICAL_END_OF_GENERATION: *end = ANET_CARD_END_LOGICAL; break;
    default: *end = ANET_CARD_END_ABORTED; break;
    }
    return ANET_CARD_OK;
}

extern "C" void anet_card_lm_close(anet_card_language_model *model) {
    delete model;
}
