// Language models on the card (specs/0092, specs/0094): read from memory without a card, loaded on
// the card from that memory, and answered through the card's chat library (specs/0093), which
// continues a conversation on the card when the worker allows it. Built against runtime line 5
// only, the line whose card runs language models.

#include "bridge.h"
#include "helpers.hpp"
#include "language_helpers.hpp"

#include "anet_accel/buffer.hpp"
#include "anet_accel/expected.hpp"
#include "anet_accel/generative/llm/llm.hpp"
#include "anet_accel/hef.hpp"
#include "anet_accel_generative/constants.hpp"

#include "generation_context/generation_context.hpp"
#include "generation_stream/generation_stream.hpp"

#include <nlohmann/json.hpp>

#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

using namespace anet_accel_rt;
using namespace anet_card;

struct anet_card_language_model {
    // The memory the model was loaded from, which the worker keeps mapped for the model's life.
    MemoryView model;
    anet_card_chat::SyncGenerationContext context;
};

namespace {

// The embedded resources a compiled language model carries, by the runtime's own names
// (its common/generative/constants.hpp, which build-npu-card-worker installs beside the headers).
const std::string &TOKENIZER_RESOURCE = generative::TOKENIZER;
const std::string &CONFIGURATION_RESOURCE = generative::ANET_ACCEL_CONFIG_JSON;

// The name the chat library keeps for the loaded model; the worker holds one model.
const std::string MODEL_NAME = "model";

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
    // specs/0096 CVL-2: a vision-language model's configuration names its image pad token.
    const auto &config = parsed.value().local_resources_buffers.at(CONFIGURATION_RESOURCE);
    const auto config_json = nlohmann::json::parse(config->data(), config->data() + config->size(),
                                                   nullptr, /*allow_exceptions=*/false);
    if (config_json.is_discarded() || !config_json.is_object()) {
        return fail(ANET_CARD_NOT_A_COMPILED_MODEL, message, message_size,
                    "the compiled model's " + CONFIGURATION_RESOURCE + " is not a JSON object");
    }
    const bool vision = config_json.contains("image_pad");
    // specs/0097 CST-2: a speech-to-text model's configuration names its mel bins and task tokens.
    const bool speech =
        config_json.contains("num_mel_bins") && config_json.contains("task_transcribe_token_id");
    std::string out = "{\"vision\":" + std::string(vision ? "true" : "false") +
                      ",\"speech\":" + std::string(speech ? "true" : "false") +
                      ",\"resources\":[" + found + "],\"chunks\":" +
                      std::to_string(parsed.value().chunks.size()) +
                      ",\"bytes\":" + std::to_string(parsed.value().total_hef_size) + "}";
    *description_json = copy_out(out);
    if (*description_json == nullptr) {
        return fail(ANET_CARD_RUNTIME_ERROR, message, message_size, "out of memory");
    }
    return ANET_CARD_OK;
}

extern "C" int anet_card_lm_open(const void *bytes, size_t size, anet_card_language_model **model,
                                 char *message, size_t message_size) {
    auto handle = std::make_unique<anet_card_language_model>();
    handle->model = view_of(bytes, size);
    try {
        // The chat library sends the model from this memory, never from a copy on the card.
        handle->context.lock()->load_model(MODEL_NAME, handle->model, std::nullopt);
    } catch (const anet_accel_rt_error &error) {
        return status_failed(error.status(), "the language model does not load on the card", message,
                             message_size);
    } catch (const std::exception &error) {
        return fail(ANET_CARD_RUNTIME_ERROR, message, message_size,
                    std::string("the language model does not load on the card: ") + error.what());
    }
    *model = handle.release();
    return ANET_CARD_OK;
}

extern "C" int anet_card_lm_generate(anet_card_language_model *model, const char *const *messages,
                                     size_t message_count, const char *const *tools,
                                     size_t tool_count, const char *template_settings_json,
                                     int fresh, const anet_card_generation_settings *settings,
                                     anet_card_piece_fn on_piece, anet_card_prompted_fn on_prompted,
                                     void *context, int *end, uint32_t *pieces,
                                     char **tool_calls_json, char *message, size_t message_size) {
    *pieces = 0;
    *tool_calls_json = nullptr;
    nlohmann::json calls = nlohmann::json::array();
    try {
        auto handle = model->context.lock();
        if (fresh != 0) {
            handle->start_fresh(template_settings_json);
        }
        const size_t before = handle->context_usage();
        auto params = handle->create_generator_params();
        int code = settings_into(params, settings, message, message_size);
        if (code != ANET_CARD_OK) {
            return code;
        }
        const bool tools_requested = tool_count > 0;
        const anet_card_chat::Generation generation{MODEL_NAME, model->model,
            std::vector<std::string>(messages, messages + message_count), params, std::nullopt,
            std::vector<std::string>(tools, tools + tool_count)};
        auto completion = handle->generate_one(generation);
        const auto eos_token = handle->get_generation_recovery_sequence();
        const auto &parser = handle->tool_call_parser();
        anet_card_chat::GenerationStream stream(std::move(handle), std::move(completion), eos_token, parser,
                                                tools_requested);

        bool prompted = false;
        bool stopped = false;
        std::string usage_error;
        anet_card_chat::GenerationEvent event;
        while (stream.next(event)) {
            if (!prompted) {
                // Once the first tokens are out the prompt is read: what the context gained beyond
                // the tokens generated is the prompt (specs/0094 CCR-3).
                const size_t usage = stream.context_usage();
                const size_t generated = static_cast<size_t>(event.tokens);
                if (usage < before || usage - before < generated) {
                    // The stream is drained to its final event so the card's context ends in a
                    // known state before the error is returned.
                    usage_error = "the card's context holds " + std::to_string(usage) +
                                  " tokens, fewer than the " + std::to_string(before) +
                                  " before the prompt plus the " + std::to_string(generated) +
                                  " generated";
                    stream.abort();
                    stopped = true;
                } else if (on_prompted(context, static_cast<uint32_t>(usage - before - generated),
                                       static_cast<uint32_t>(before)) != 0) {
                    stream.abort();
                    stopped = true;
                }
                prompted = true;
            }
            if (!stopped && !event.text.empty() &&
                on_piece(context, event.text.data(), event.text.size()) != 0) {
                stream.abort();
                stopped = true;
            }
            if (event.kind == anet_card_chat::GenerationEvent::Kind::FINAL) {
                *pieces = static_cast<uint32_t>(event.tokens);
                // specs/0095 CTC-3: the calls the library parsed from the whole answer.
                for (const auto &call : event.tool_calls) {
                    calls.push_back({{"name", call.name}, {"arguments", call.arguments.dump()}});
                }
                if (stopped) {
                    *end = ANET_CARD_END_ABORTED;
                } else if (event.finished_reason == anet_card_chat::GenerationContext::GenerationFinishedReason::LENGTH) {
                    *end = ANET_CARD_END_MAX_TOKENS;
                } else {
                    *end = ANET_CARD_END_LOGICAL;
                }
            }
        }
        if (!usage_error.empty()) {
            return fail(ANET_CARD_RUNTIME_ERROR, message, message_size,
                        "the prompt's token count cannot be read: " + usage_error);
        }
    } catch (const anet_accel_rt_error &error) {
        return status_failed(error.status(), "the answer failed", message, message_size);
    } catch (const std::exception &error) {
        return fail(ANET_CARD_RUNTIME_ERROR, message, message_size,
                    std::string("the answer failed: ") + error.what());
    }
    *tool_calls_json = copy_out(calls.dump());
    if (*tool_calls_json == nullptr) {
        return fail(ANET_CARD_RUNTIME_ERROR, message, message_size, "out of memory");
    }
    return ANET_CARD_OK;
}

extern "C" void anet_card_lm_close(anet_card_language_model *model) {
    delete model;
}
