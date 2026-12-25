#include "wrapper_chat.h"

#include <chrono>
#include <ctime>
#include <exception>
#include <memory>
#include <new>
#include <set>
#include <string>
#include <utility>

#include <nlohmann/json.hpp>

#include "native/common/chat.h"
#include "native/common/common.h"

using json = nlohmann::ordered_json;

struct lm_ext_chat_format {
    common_chat_templates_ptr templates;
};

struct lm_ext_chat_reader {
    common_chat_parser_params params;
};

// No exception's text leaves this file: it can quote the conversation (specs/0170, TCL-13).
template <typename Operation>
static lm_ext_status without_exceptions(Operation && operation) {
    try {
        return operation();
    } catch (const std::bad_alloc &) {
        return LM_EXT_STATUS_ALLOCATION_FAILED;
    } catch (...) {
        return LM_EXT_STATUS_EXCEPTION;
    }
}

static lm_ext_status give_json(const json & value, char ** out_json) {
    *out_json = lm_ext_dup_string(value.dump());
    return *out_json ? LM_EXT_STATUS_OK : LM_EXT_STATUS_ALLOCATION_FAILED;
}

extern "C" lm_ext_status lm_ext_chat_format_init(
    const char * template_source,
    const char * bos_token,
    const char * eos_token,
    struct lm_ext_chat_format ** out_format) {
    if (!template_source || !*template_source || !bos_token || !eos_token || !out_format) {
        return LM_EXT_STATUS_INVALID_ARGUMENT;
    }
    *out_format = nullptr;
    return without_exceptions([&] {
        auto format = std::make_unique<lm_ext_chat_format>();
        format->templates = common_chat_templates_init(nullptr, template_source, bos_token, eos_token);
        *out_format = format.release();
        return LM_EXT_STATUS_OK;
    });
}

extern "C" void lm_ext_chat_format_free(struct lm_ext_chat_format * format) {
    delete format;
}

extern "C" lm_ext_status lm_ext_chat_format_render(
    const struct lm_ext_chat_format * format,
    const char * request_json,
    char ** out_rendered_json) {
    if (!format || !request_json || !out_rendered_json) {
        return LM_EXT_STATUS_INVALID_ARGUMENT;
    }
    *out_rendered_json = nullptr;
    return without_exceptions([&] {
        const auto request = json::parse(request_json);

        common_chat_templates_inputs inputs;
        inputs.messages            = common_chat_msgs_parse_oaicompat(request.at("messages"));
        inputs.tools               = common_chat_tools_parse_oaicompat(request.at("tools"));
        inputs.tool_choice         = common_chat_tool_choice_parse_oaicompat(request.at("tool_choice").get<std::string>());
        inputs.parallel_tool_calls = request.at("parallel_tool_calls").get<bool>();
        inputs.enable_thinking     = request.at("enable_thinking").get<bool>();
        inputs.reasoning_format    = COMMON_REASONING_FORMAT_DEEPSEEK;
        inputs.now                 = std::chrono::system_clock::from_time_t(request.at("time").get<std::time_t>());
        inputs.time_formats        = std::make_shared<std::set<std::string>>();
        for (const auto & variable : request.at("template_variables").items()) {
            inputs.chat_template_kwargs[variable.key()] = variable.value().dump();
        }

        const auto params = common_chat_templates_apply(format->templates.get(), inputs);

        auto triggers = json::array();
        for (const auto & trigger : params.grammar_triggers) {
            std::string pattern = trigger.value;
            switch (trigger.type) {
                case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:
                    pattern = regex_escape(trigger.value);
                    break;
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
                    break;
                case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL:
                    return LM_EXT_STATUS_EXCEPTION;
            }
            triggers.push_back({
                { "word",    trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD ? json(trigger.value) : json() },
                { "pattern", pattern },
            });
        }

        return give_json(
            json{
                { "prompt",             params.prompt },
                { "time_formats",       *inputs.time_formats },
                { "grammar",            params.grammar },
                { "grammar_lazy",       params.grammar_lazy },
                { "triggers",           triggers },
                { "generation_prompt",  params.generation_prompt },
                { "stops",              params.additional_stops },
                { "format_id",          static_cast<int>(params.format) },
                { "parser",             params.parser },
            },
            out_rendered_json);
    });
}

extern "C" lm_ext_status lm_ext_chat_reader_init(
    int format_id,
    const char * generation_prompt,
    const char * parser,
    struct lm_ext_chat_reader ** out_reader) {
    if (format_id < 0 || format_id >= COMMON_CHAT_FORMAT_COUNT || !generation_prompt || !parser || !*parser || !out_reader) {
        return LM_EXT_STATUS_INVALID_ARGUMENT;
    }
    *out_reader = nullptr;
    return without_exceptions([&] {
        auto reader = std::make_unique<lm_ext_chat_reader>();
        reader->params.format            = static_cast<common_chat_format>(format_id);
        reader->params.generation_prompt = generation_prompt;
        reader->params.reasoning_format  = COMMON_REASONING_FORMAT_DEEPSEEK;
        reader->params.parser.load(parser);
        *out_reader = reader.release();
        return LM_EXT_STATUS_OK;
    });
}

extern "C" void lm_ext_chat_reader_free(struct lm_ext_chat_reader * reader) {
    delete reader;
}

extern "C" lm_ext_status lm_ext_chat_reader_read(
    const struct lm_ext_chat_reader * reader,
    const char * text,
    size_t text_bytes,
    bool is_partial,
    char ** out_message_json) {
    if (!reader || (!text && text_bytes > 0) || !out_message_json) {
        return LM_EXT_STATUS_INVALID_ARGUMENT;
    }
    *out_message_json = nullptr;
    return without_exceptions([&] {
        const std::string answer = text_bytes > 0 ? std::string(text, text_bytes) : std::string();
        const auto message = common_chat_parse(answer, is_partial, reader->params);

        auto calls = json::array();
        for (const auto & call : message.tool_calls) {
            calls.push_back({ { "name", call.name }, { "arguments", call.arguments } });
        }
        return give_json(
            json{
                { "content",           message.content },
                { "reasoning_content", message.reasoning_content },
                { "tool_calls",        calls },
            },
            out_message_json);
    });
}

extern "C" lm_ext_status lm_ext_sampler_apply(
    struct lm_sampler * sampler,
    struct lm_token_data_array * candidates) {
    if (!sampler || !candidates) {
        return LM_EXT_STATUS_INVALID_ARGUMENT;
    }
    return without_exceptions([&] {
        lm_sampler_apply(sampler, candidates);
        return LM_EXT_STATUS_OK;
    });
}
