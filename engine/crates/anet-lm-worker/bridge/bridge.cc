// The Intel language-model worker's bridge to the engine/lm runtime (specs/0100 ILM-5, ILM-6,
// specs/0108 INP-2 to INP-4, INP-8): the tokenizer and the pipeline are built from the sealed
// copies' memory through the runtime's memory constructors, so no model file is opened by path but
// the NPU blob and its weights, which the runtime imports only by path and the worker names by the
// sealed copies' /proc/self/fd names.
#include "bridge.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "anet_lm/chat_history.hpp"
#include "anet_lm/json_container.hpp"
#include "anet_lm/llm_pipeline.hpp"
#include "anet_lm/tokenizer.hpp"
#include "openvino/openvino.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"

// The pipeline is neither copied nor moved, so it is built in place behind a pointer.
struct anet_lm_model {
    ov::anet_lm::Tokenizer tokenizer;
    std::unique_ptr<ov::anet_lm::LLMPipeline> pipeline;
    uint32_t prompt_token_limit;
};

namespace {

int fail(int code, char *message, size_t message_size, const std::string &text) {
    if (message != nullptr && message_size > 0) {
        const size_t length = text.size() < message_size - 1 ? text.size() : message_size - 1;
        std::memcpy(message, text.data(), length);
        message[length] = '\0';
    }
    return code;
}

char *copy_out(const std::string &text) {
    char *copy = static_cast<char *>(std::malloc(text.size() + 1));
    if (copy != nullptr) {
        std::memcpy(copy, text.data(), text.size());
        copy[text.size()] = '\0';
    }
    return copy;
}

void append_json_string(std::string &out, const std::string &text) {
    out += '"';
    for (const char character : text) {
        if (character == '"' || character == '\\') {
            out += '\\';
            out += character;
        } else if (static_cast<unsigned char>(character) < 0x20) {
            char escaped[8];
            std::snprintf(escaped, sizeof escaped, "\\u%04x", character);
            out += escaped;
        } else {
            out += character;
        }
    }
    out += '"';
}

std::string text_of(anet_lm_bytes bytes) {
    return std::string(static_cast<const char *>(bytes.bytes), bytes.size);
}

// The tensor wraps the sealed copy's mapping; the runtime reads the weights from it in place.
ov::Tensor tensor_of(anet_lm_bytes bytes) {
    return ov::Tensor(ov::element::u8, ov::Shape{bytes.size}, const_cast<void *>(bytes.bytes));
}

ov::AnyMap pipeline_properties(const std::string &device, uint32_t threads,
                               uint32_t prompt_token_limit, const char *npu_blob_path,
                               const char *npu_weights_path) {
    ov::AnyMap properties;
    if (npu_blob_path != nullptr) {
        // The runtime's NPU path imports the blob from BLOB_PATH instead of compiling the model;
        // the blob carries no weights, which the plugin reads from WEIGHTS_PATH.
        properties["BLOB_PATH"] = std::string(npu_blob_path);
        properties["WEIGHTS_PATH"] = std::string(npu_weights_path);
    }
    if (device == "NPU" && npu_blob_path == nullptr) {
        properties["MAX_PROMPT_LEN"] = static_cast<int64_t>(prompt_token_limit);
    }
    if (device == "CPU") {
        properties["INFERENCE_NUM_THREADS"] = static_cast<int>(threads);
#if defined(__aarch64__)
        // The arm64 CPU plugin cannot create the matrix-multiply primitive at its default f16
        // inference precision ("unsupported isa", specs/0083 finding of 2026-11-22), so the model
        // runs in f32 with dynamic quantization off, which every CPU supports.
        properties["INFERENCE_PRECISION_HINT"] = "f32";
        properties["KV_CACHE_PRECISION"] = "f32";
        properties["DYNAMIC_QUANTIZATION_GROUP_SIZE"] = "0";
#endif
    }
    return properties;
}

// The prompt the model's chat template renders for the messages and tools, as the model reads it.
std::string render_prompt(anet_lm_model *model, const char *messages_json,
                          const char *extra_context_json, const char *tools_json) {
    const ov::anet_lm::ChatHistory history(
        ov::anet_lm::JsonContainer::from_json_string(messages_json));
    const auto extra_context = ov::anet_lm::JsonContainer::from_json_string(extra_context_json);
    const auto tools = ov::anet_lm::JsonContainer::from_json_string(tools_json);
    std::optional<ov::anet_lm::JsonContainer> tools_given;
    if (tools.size() > 0) {
        tools_given = tools;
    }
    return model->tokenizer.apply_chat_template(history, /*add_generation_prompt=*/true, {},
                                                tools_given, extra_context);
}

struct Callbacks {
    anet_lm_piece_fn on_piece;
    void *context;
    bool aborted;
};

} // namespace

extern "C" int anet_lm_devices(char **devices_json, char *message, size_t message_size) {
    try {
        ov::Core core;
        std::string out = "[";
        bool first = true;
        for (const auto &device : core.get_available_devices()) {
            if (!first) {
                out += ",";
            }
            first = false;
            append_json_string(out, device);
        }
        out += "]";
        *devices_json = copy_out(out);
        if (*devices_json == nullptr) {
            return fail(ANET_LM_FAILED, message, message_size, "out of memory");
        }
        return ANET_LM_OK;
    } catch (const std::exception &error) {
        return fail(ANET_LM_FAILED, message, message_size,
                    std::string("the devices could not be listed: ") + error.what());
    } catch (...) {
        return fail(ANET_LM_FAILED, message, message_size,
                    "the devices could not be listed: unknown C++ exception");
    }
}

extern "C" int anet_lm_npu_driver_version(uint32_t *version, char *message,
                                          size_t message_size) {
    try {
        ov::Core core;
        *version = core.get_property("NPU", ov::intel_npu::driver_version);
        return ANET_LM_OK;
    } catch (const std::exception &error) {
        return fail(ANET_LM_FAILED, message, message_size,
                    std::string("the NPU driver version could not be read: ") + error.what());
    } catch (...) {
        return fail(ANET_LM_FAILED, message, message_size,
                    "the NPU driver version could not be read: unknown C++ exception");
    }
}

extern "C" int anet_lm_open(anet_lm_bytes model_xml, anet_lm_bytes weights,
                            anet_lm_bytes tokenizer_xml, anet_lm_bytes tokenizer_weights,
                            anet_lm_bytes detokenizer_xml, anet_lm_bytes detokenizer_weights,
                            const char *device, uint32_t threads,
                            uint32_t prompt_token_limit, const char *npu_blob_path,
                            const char *npu_weights_path,
                            anet_lm_model **model, char *message, size_t message_size) {
    if (prompt_token_limit == 0) {
        return fail(ANET_LM_REFUSED, message, message_size,
                    "the prompt token limit must be greater than 0");
    }
    if ((npu_blob_path == nullptr) != (npu_weights_path == nullptr)) {
        return fail(ANET_LM_REFUSED, message, message_size,
                    "an NPU blob needs both its path and its weights' path");
    }
    try {
        ov::anet_lm::Tokenizer tokenizer(text_of(tokenizer_xml), tensor_of(tokenizer_weights),
                                         text_of(detokenizer_xml), tensor_of(detokenizer_weights));
        auto handle =
            std::make_unique<anet_lm_model>(anet_lm_model{tokenizer, nullptr, prompt_token_limit});
        handle->pipeline = std::make_unique<ov::anet_lm::LLMPipeline>(
            text_of(model_xml), tensor_of(weights), handle->tokenizer, device,
            pipeline_properties(device, threads, prompt_token_limit, npu_blob_path,
                                npu_weights_path));
        *model = handle.release();
        return ANET_LM_OK;
    } catch (const std::exception &error) {
        return fail(ANET_LM_FAILED, message, message_size,
                    std::string("the language model does not load: ") + error.what());
    } catch (...) {
        return fail(ANET_LM_FAILED, message, message_size,
                    "the language model does not load: unknown C++ exception");
    }
}

extern "C" int anet_lm_generate(anet_lm_model *model, const char *messages_json,
                                const char *extra_context_json, const char *tools_json,
                                const char *json_schema, const anet_lm_settings *settings,
                                const int64_t *stop_tokens, size_t stop_token_count,
                                anet_lm_prompted_fn on_prompted, anet_lm_piece_fn on_piece,
                                void *context, uint32_t *generated_tokens, int *end,
                                char *message, size_t message_size) {
    *generated_tokens = 0;
    *end = ANET_LM_END_FINISHED;
    std::string prompt;
    try {
        prompt = render_prompt(model, messages_json, extra_context_json, tools_json);
    } catch (const std::exception &error) {
        return fail(ANET_LM_REFUSED, message, message_size,
                    std::string("the model's chat template does not take the messages: ") +
                        error.what());
    } catch (...) {
        return fail(ANET_LM_REFUSED, message, message_size,
                    "the model's chat template failed: unknown C++ exception");
    }
    std::optional<ov::anet_lm::StructuredOutputConfig> structured;
    if (json_schema != nullptr) {
        try {
            ov::anet_lm::StructuredOutputConfig schema_config;
            schema_config.json_schema = std::string(json_schema);
            schema_config.validate(model->tokenizer);
            structured = schema_config;
        } catch (const std::exception &error) {
            return fail(ANET_LM_REFUSED, message, message_size,
                        std::string("the runtime's grammar library cannot hold the answer to the "
                                    "JSON schema: ") +
                            error.what());
        } catch (...) {
            return fail(ANET_LM_REFUSED, message, message_size,
                        "the runtime's grammar library failed: unknown C++ exception");
        }
    }
    try {
        // The template already wrote the model's special tokens.
        const auto inputs = model->tokenizer.encode(prompt, {{"add_special_tokens", false}});
        const size_t prompt_tokens = inputs.input_ids.get_shape().at(1);
        if (prompt_tokens > model->prompt_token_limit) {
            return fail(ANET_LM_REFUSED, message, message_size,
                        "prompt length (" + std::to_string(prompt_tokens) +
                            ") exceeds the model's prompt token limit (" +
                            std::to_string(model->prompt_token_limit) + ")");
        }
        on_prompted(context, static_cast<uint32_t>(prompt_tokens));

        auto config = model->pipeline->get_generation_config();
        config.max_new_tokens = settings->max_tokens;
        config.do_sample = settings->temperature > 0.0f;
        if (config.do_sample) {
            config.temperature = settings->temperature;
        }
        if (settings->top_p >= 0.0f) {
            config.top_p = settings->top_p;
        }
        if (settings->top_k > 0) {
            config.top_k = settings->top_k;
        }
        if (settings->has_seed != 0) {
            config.rng_seed = settings->seed;
        }
        for (size_t index = 0; index < stop_token_count; ++index) {
            config.stop_token_ids.insert(stop_tokens[index]);
        }
        config.structured_output_config = structured;

        Callbacks callbacks{on_piece, context, false};
        std::function<ov::anet_lm::StreamingStatus(std::string)> streamer =
            [&callbacks](std::string text) {
                if (callbacks.on_piece(callbacks.context, text.data(), text.size()) != 0) {
                    callbacks.aborted = true;
                    return ov::anet_lm::StreamingStatus::STOP;
                }
                return ov::anet_lm::StreamingStatus::RUNNING;
            };
        auto results = model->pipeline->generate(ov::anet_lm::EncodedInputs(inputs), config, streamer);
        *generated_tokens = static_cast<uint32_t>(results.perf_metrics.get_num_generated_tokens());
        if (callbacks.aborted) {
            *end = ANET_LM_END_ABORTED;
        } else if (!results.finish_reasons.empty() &&
                   results.finish_reasons.front() == ov::anet_lm::GenerationFinishReason::LENGTH) {
            *end = ANET_LM_END_MAX_TOKENS;
        }
        return ANET_LM_OK;
    } catch (const std::exception &error) {
        return fail(ANET_LM_FAILED, message, message_size,
                    std::string("the answer failed: ") + error.what());
    } catch (...) {
        return fail(ANET_LM_FAILED, message, message_size,
                    "the answer failed: unknown C++ exception");
    }
}

extern "C" int anet_lm_count(anet_lm_model *model, const char *messages_json,
                             const char *extra_context_json, const char *tools_json,
                             uint32_t *prompt_tokens, char *message, size_t message_size) {
    *prompt_tokens = 0;
    std::string prompt;
    try {
        prompt = render_prompt(model, messages_json, extra_context_json, tools_json);
    } catch (const std::exception &error) {
        return fail(ANET_LM_REFUSED, message, message_size,
                    std::string("the model's chat template does not take the messages: ") +
                        error.what());
    } catch (...) {
        return fail(ANET_LM_REFUSED, message, message_size,
                    "the model's chat template failed: unknown C++ exception");
    }
    try {
        // The template already wrote the model's special tokens, as for an answer.
        const auto inputs = model->tokenizer.encode(prompt, {{"add_special_tokens", false}});
        *prompt_tokens = static_cast<uint32_t>(inputs.input_ids.get_shape().at(1));
        return ANET_LM_OK;
    } catch (const std::exception &error) {
        return fail(ANET_LM_FAILED, message, message_size,
                    std::string("the prompt could not be counted: ") + error.what());
    } catch (...) {
        return fail(ANET_LM_FAILED, message, message_size,
                    "the prompt could not be counted: unknown C++ exception");
    }
}

extern "C" void anet_lm_close(anet_lm_model *model) {
    try {
        delete model;
    } catch (...) {
    }
}

extern "C" void anet_lm_free(char *text) { std::free(text); }
