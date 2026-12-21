// The AMD NPU language-model worker's bridge to the engine/npu-lm runtime (specs/0107 NAB-4,
// NAB-5): the model's frontend is picked from its catalog entry, loaded from the folder of links
// the worker made to the sealed copies, and asked one answer at a time from an empty context, its
// text streamed to the worker as it comes.
#include "npu_lm_bridge.h"

#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <streambuf>
#include <string>

#include "AutoModel/all_models.hpp"

struct anet_npu_lm_model {
    anet_npu_lm::frontend::FrontendPtr frontend;
};

namespace {

// The NPU's power setting the runtime opens the device with on Linux (it changes nothing there).
const char *const POWER_MODE = "performance";
// The template setting the API sends and the switch the runtime's frontends read for it.
const char *const THINKING_SETTING = "enable_thinking";
const char *const THINKING_SWITCH = "enable_think";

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

// How many leading bytes of `text` end on a whole UTF-8 character: the runtime writes a token's
// bytes, which can stop inside a character, and the worker sends text.
size_t complete_utf8_length(const std::string &text) {
    size_t end = text.size();
    // A character is at most four bytes, so only the last three can start an unfinished one.
    for (size_t back = 1; back <= 3 && back <= text.size(); ++back) {
        const auto byte = static_cast<unsigned char>(text[text.size() - back]);
        if ((byte & 0xC0) == 0x80) {
            continue;
        }
        size_t length = 1;
        if ((byte & 0xE0) == 0xC0) {
            length = 2;
        } else if ((byte & 0xF0) == 0xE0) {
            length = 3;
        } else if ((byte & 0xF8) == 0xF0) {
            length = 4;
        }
        if (length > back) {
            end = text.size() - back;
        }
        break;
    }
    return end;
}

// The stream the runtime writes an answer to: whole characters go to the worker's callback as they
// complete; the callback's refusal stops the answer.
class PieceBuffer : public std::streambuf {
  public:
    PieceBuffer(anet_npu_lm_piece_fn on_piece, void *context)
        : on_piece_(on_piece), context_(context) {}

    bool stopped() const { return stopped_; }

    // What is left once the answer ends: an unfinished character, sent as it is.
    void finish() {
        if (!pending_.empty()) {
            send(pending_);
            pending_.clear();
        }
    }

  protected:
    int_type overflow(int_type character) override {
        if (traits_type::eq_int_type(character, traits_type::eof())) {
            return traits_type::not_eof(character);
        }
        const char byte = traits_type::to_char_type(character);
        take(&byte, 1);
        return character;
    }

    std::streamsize xsputn(const char *text, std::streamsize length) override {
        take(text, static_cast<size_t>(length));
        return length;
    }

  private:
    void take(const char *text, size_t length) {
        pending_.append(text, length);
        const size_t complete = complete_utf8_length(pending_);
        if (complete > 0) {
            send(pending_.substr(0, complete));
            pending_.erase(0, complete);
        }
    }

    void send(const std::string &text) {
        if (!stopped_ && on_piece_(context_, text.data(), text.size()) != 0) {
            stopped_ = true;
        }
    }

    anet_npu_lm_piece_fn on_piece_;
    void *context_;
    std::string pending_;
    bool stopped_ = false;
};

// The request's sampling, with every step it did not ask for left out.
sampler_config sampling_of(const anet_npu_lm_settings *settings) {
    sampler_config config;
    config.temperature = settings->temperature;
    config.top_k = settings->top_k > 0 ? static_cast<int>(settings->top_k) : 0;
    config.top_p = settings->top_p >= 0.0f ? settings->top_p : 1.0f;
    config.min_p = 0.0f;
    config.rep_penalty = 1.0f;
    config.freq_penalty = 0.0f;
    config.pre_penalty = 0.0f;
    config.has_rng_seed = settings->has_seed != 0;
    config.rng_seed = settings->seed;
    return config;
}

} // namespace

extern "C" int anet_npu_lm_devices(char **devices_json, char *message, size_t message_size) {
    try {
        utils::require_npu_device(nullptr, POWER_MODE);
        *devices_json = copy_out("[\"NPU\"]");
        if (*devices_json == nullptr) {
            return fail(ANET_NPU_LM_FAILED, message, message_size, "out of memory");
        }
        return ANET_NPU_LM_OK;
    } catch (const std::exception &error) {
        return fail(ANET_NPU_LM_FAILED, message, message_size,
                    std::string("the NPU could not be opened: ") + error.what());
    } catch (...) {
        return fail(ANET_NPU_LM_FAILED, message, message_size,
                    "the NPU could not be opened: unknown C++ exception");
    }
}

extern "C" int anet_npu_lm_open(const char *model_folder, const char *xclbin_root,
                                const char *catalog_entry_json, uint32_t context_tokens,
                                anet_npu_lm_model **model, char *message, size_t message_size) {
    if (xclbin_root == nullptr || *xclbin_root == '\0') {
        return fail(ANET_NPU_LM_REFUSED, message, message_size, "xclbin root path is empty");
    }
    nlohmann::ordered_json entry;
    std::string family;
    try {
        entry = nlohmann::ordered_json::parse(catalog_entry_json);
        family = entry.at("details").at("family").get<std::string>();
    } catch (const std::exception &error) {
        return fail(ANET_NPU_LM_REFUSED, message, message_size,
                    std::string("the catalog entry does not name a family: ") + error.what());
    } catch (...) {
        return fail(ANET_NPU_LM_REFUSED, message, message_size,
                    "the catalog entry could not be parsed: unknown C++ exception");
    }
    try {
        utils::set_xclbin_path_override(xclbin_root);
        auto &frontends = anet_npu_lm::frontend::FrontendRegistry::instance();
        if (!frontends.has(family)) {
            return fail(ANET_NPU_LM_REFUSED, message, message_size,
                        "the runtime has no model of the family " + family);
        }
        const nlohmann::json plain_entry = nlohmann::json::parse(entry.dump());
        const ModelLoadPlan plan{family, family, plain_entry,
                                 anet_npu_lm::backend::resolve_model_backend(plain_entry, "")};
        auto *device = plan.prepare_device(nullptr, POWER_MODE);
        auto handle = std::make_unique<anet_npu_lm_model>(
            anet_npu_lm_model{frontends.create(family, device)});
        // No saved prompts: every answer starts from an empty context, so nothing of one
        // caller's conversation is kept for another.
        handle->frontend->set_prefix_limits(-1, 0);
        handle->frontend->load_model(model_folder, entry, static_cast<int>(context_tokens),
                                     /*enable_preemption=*/false, plan.selection.backend);
        handle->frontend->save_request_settings();
        *model = handle.release();
        return ANET_NPU_LM_OK;
    } catch (const std::exception &error) {
        return fail(ANET_NPU_LM_FAILED, message, message_size,
                    std::string("the language model does not load: ") + error.what());
    } catch (...) {
        return fail(ANET_NPU_LM_FAILED, message, message_size,
                    "the language model does not load: unknown C++ exception");
    }
}

extern "C" int anet_npu_lm_generate(anet_npu_lm_model *model, const char *messages_json,
                                    const char *tools_json, const char *template_settings_json,
                                    const anet_npu_lm_settings *settings,
                                    anet_npu_lm_prompted_fn on_prompted,
                                    anet_npu_lm_piece_fn on_piece, void *context,
                                    uint32_t *generated_tokens, int *end, char *message,
                                    size_t message_size) {
    *generated_tokens = 0;
    *end = ANET_NPU_LM_END_FINISHED;
    AutoModel &frontend = *model->frontend;
    lm_uniform_input_t input;
    try {
        input.messages = nlohmann::ordered_json::parse(messages_json);
        const auto tools = nlohmann::ordered_json::parse(tools_json);
        input.tools = tools.empty() ? nlohmann::ordered_json::object() : tools;
        input.requested_max_new_tokens = static_cast<int>(settings->max_tokens);
        frontend.clear_context();
        frontend.restore_request_settings();
        sampler_config sampling = sampling_of(settings);
        frontend.set_sampler(sampling);
        const auto template_settings = nlohmann::json::parse(template_settings_json);
        for (const auto &[name, value] : template_settings.items()) {
            if (name != THINKING_SETTING) {
                return fail(ANET_NPU_LM_REFUSED, message, message_size,
                            "the AMD NPU language worker takes no template setting " + name);
            }
            if (!frontend.configure_parameter(std::string(THINKING_SWITCH), value.get<bool>())) {
                return fail(ANET_NPU_LM_REFUSED, message, message_size,
                            "the model has no thinking switch for " + name);
            }
        }
    } catch (const std::exception &error) {
        return fail(ANET_NPU_LM_REFUSED, message, message_size,
                    std::string("the request does not fit the model: ") + error.what());
    } catch (...) {
        return fail(ANET_NPU_LM_REFUSED, message, message_size,
                    "the request does not fit the model: unknown C++ exception");
    }
    try {
        chat_meta_info_t meta;
        if (!frontend.insert(meta, input)) {
            const std::string reason =
                meta.error_message.empty() ? "the prompt was not read" : meta.error_message;
            return fail(meta.error_code == 400 ? ANET_NPU_LM_REFUSED : ANET_NPU_LM_FAILED, message,
                        message_size, reason);
        }
        on_prompted(context, static_cast<uint32_t>(meta.prompt_tokens));
        PieceBuffer pieces(on_piece, context);
        std::ostream stream(&pieces);
        frontend.generate(meta, static_cast<int>(settings->max_tokens), stream,
                          [&pieces] { return pieces.stopped(); });
        stream.flush();
        pieces.finish();
        *generated_tokens = static_cast<uint32_t>(meta.generated_tokens);
        switch (meta.stop_reason) {
        case MAX_LENGTH_REACHED:
            *end = ANET_NPU_LM_END_MAX_TOKENS;
            break;
        case CANCEL_DETECTED:
            *end = ANET_NPU_LM_END_ABORTED;
            break;
        case ERROR_DETECTED:
            return fail(ANET_NPU_LM_FAILED, message, message_size,
                        meta.error_message.empty() ? "the answer failed" : meta.error_message);
        case EOT_DETECTED:
        case TOOL_DETECTED:
            break;
        }
        if (pieces.stopped()) {
            *end = ANET_NPU_LM_END_ABORTED;
        }
        return ANET_NPU_LM_OK;
    } catch (const ModelRequestError &error) {
        return fail(error.http_code() == 400 ? ANET_NPU_LM_REFUSED : ANET_NPU_LM_FAILED, message,
                    message_size, error.what());
    } catch (const std::exception &error) {
        return fail(ANET_NPU_LM_FAILED, message, message_size,
                    std::string("the answer failed: ") + error.what());
    } catch (...) {
        return fail(ANET_NPU_LM_FAILED, message, message_size,
                    "the answer failed: unknown C++ exception");
    }
}

extern "C" void anet_npu_lm_close(anet_npu_lm_model *model) {
    try {
        delete model;
    } catch (...) {
    }
}

extern "C" void anet_npu_lm_free(char *text) { std::free(text); }
