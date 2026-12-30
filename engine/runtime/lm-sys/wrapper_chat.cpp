#include "wrapper_chat.h"

#include <chrono>
#include <ctime>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <set>
#include <string>
#include <utility>

#include "native/common/chat.h"
#include "native/common/common.h"
#include "native/common/json.h"

using json = common_json;

struct lm_ext_chat_format {
    common_chat_templates_ptr templates;
    common_peg_tokens specials;
};

struct lm_ext_chat_reader {
    common_chat_parser_params params;
    common_peg_tokens specials;
};

// Stands for a token that is no control token. The parser takes the text from one token to the next
// as that token's, so every one needs a start.
static constexpr lm_token ORDINARY_TOKEN = std::numeric_limits<lm_token>::max();

static void mark_ordinary(common_chat_input & input, size_t start) {
    if (start < input.size() && input.tokens[start] == LM_TOKEN_NULL) {
        input.tokens[start] = ORDINARY_TOKEN;
    }
}

// Notes that the text from `start` to `end` is the token `id`. The text of a control token may stand
// behind the rest of a character the token before it left unfinished.
static void mark_token(
    common_chat_input & input, const common_peg_tokens & specials, lm_token id, size_t start, size_t end) {
    mark_ordinary(input, start);
    mark_ordinary(input, end);
    const auto special = specials.tokens.find(id);
    if (special == specials.tokens.end()) {
        return;
    }
    const std::string & text = special->second.text;
    if (text.empty() || end > input.size() || end < start + text.size()) {
        return;
    }
    const size_t text_start = end - text.size();
    if (input.text.compare(text_start, text.size(), text) == 0) {
        input.tokens[text_start] = id;
    }
}

// `text` of a template, in which a control token's text is always that token.
static common_chat_input template_input(const std::string & text, const common_peg_tokens & specials) {
    common_chat_input input(text);
    for (size_t at = 0; at < text.size();) {
        const common_peg_token * longest = nullptr;
        lm_token longest_id = LM_TOKEN_NULL;
        for (const auto & [id, special] : specials.tokens) {
            if (!special.text.empty() && (!longest || special.text.size() > longest->text.size()) &&
                text.compare(at, special.text.size(), special.text) == 0) {
                longest    = &special;
                longest_id = id;
            }
        }
        if (longest) {
            input.tokens[at] = longest_id;
            at += longest->text.size();
        } else {
            mark_ordinary(input, at);
            ++at;
        }
    }
    return input;
}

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
    const struct lm_vocab * vocab,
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
        if (vocab) {
            format->specials = common_peg_tokens(vocab);
            common_chat_templates_set_specials(format->templates.get(), format->specials);
        }
        *out_format = format.release();
        return LM_EXT_STATUS_OK;
    });
}

extern "C" void lm_ext_chat_format_free(struct lm_ext_chat_format * format) {
    delete format;
}

extern "C" lm_ext_status lm_ext_chat_format_efforts(
    const struct lm_ext_chat_format * format,
    char ** out_efforts_json) {
    if (!format || !out_efforts_json) {
        return LM_EXT_STATUS_INVALID_ARGUMENT;
    }
    *out_efforts_json = nullptr;
    return without_exceptions([&] {
        const auto caps = common_chat_templates_get_caps(format->templates.get());
        return give_json(
            json{
                { "levels",  caps.at("reasoning_effort_levels") },
                { "refused", caps.at("reasoning_effort_rejected") },
            },
            out_efforts_json);
    });
}

extern "C" lm_ext_status lm_ext_chat_format_render(
    const struct lm_ext_chat_format * format,
    const char * request_json,
    char ** out_rendered_json,
    struct lm_ext_chat_reader ** out_reader) {
    if (!format || !request_json || !out_rendered_json || !out_reader) {
        return LM_EXT_STATUS_INVALID_ARGUMENT;
    }
    *out_rendered_json = nullptr;
    *out_reader = nullptr;
    return without_exceptions([&] {
        const auto request = json::parse(request_json);

        common_chat_templates_inputs inputs;
        inputs.messages            = common_chat_msgs_parse_oaicompat(request.at("messages"));
        inputs.tools               = common_chat_tools_parse_oaicompat(request.at("tools"));
        inputs.tool_choice         = common_chat_tool_choice_parse_oaicompat(request.at("tool_choice"), inputs.tools);
        // The prompt is what the template writes, and nothing the library adds to it.
        inputs.prompt_hints        = false;
        inputs.parallel_tool_calls = request.at("parallel_tool_calls").get<bool>();
        inputs.enable_thinking     = request.at("enable_thinking").get<bool>();
        inputs.reasoning_format    = COMMON_REASONING_FORMAT_DEEPSEEK;
        inputs.now                 = std::chrono::system_clock::from_time_t(static_cast<std::time_t>(request.at("time").get<int64_t>()));
        inputs.time_formats        = std::make_shared<std::set<std::string>>();
        if (request.value("continue_last_message", false)) {
            inputs.add_generation_prompt  = false;
            inputs.continue_final_message = COMMON_CHAT_CONTINUATION_CONTENT;
        }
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

        const auto starts = params.grammar_lazy ? std::vector<std::string>() : params.parser.trigger_starts();
        for (const auto & start : starts) {
            triggers.push_back({ { "word", start }, { "pattern", regex_escape(start) } });
        }

        auto thinking_ends = json::array();
        for (const auto & end : params.thinking_end_tags) {
            thinking_ends.push_back(end);
        }

        auto reader = std::make_unique<lm_ext_chat_reader>();
        reader->params                   = common_chat_parser_params(params);
        reader->params.parser            = params.parser;
        reader->params.generation_prompt = template_input(params.generation_prompt, format->specials);
        reader->specials                 = format->specials;

        const auto status = give_json(
            json{
                { "prompt",             params.prompt.str() },
                { "time_formats",       *inputs.time_formats },
                { "grammar",            params.grammar },
                { "grammar_lazy",       params.grammar_lazy },
                { "grammar_scans",      !starts.empty() && inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_AUTO },
                { "triggers",           triggers },
                { "call_name_first",    params.call_name_first },
                { "generation_prompt",  params.generation_prompt },
                { "stops",              params.additional_stops },
                { "thinks",             params.supports_thinking },
                { "thinking_start",     params.thinking_start_tag },
                { "thinking_ends",      thinking_ends },
            },
            out_rendered_json);
        if (status == LM_EXT_STATUS_OK) {
            *out_reader = reader.release();
        }
        return status;
    });
}

extern "C" void lm_ext_chat_reader_free(struct lm_ext_chat_reader * reader) {
    delete reader;
}

extern "C" lm_ext_status lm_ext_chat_reader_read(
    const struct lm_ext_chat_reader * reader,
    const char * text,
    size_t text_bytes,
    const lm_token * tokens,
    const size_t * token_ends,
    size_t token_count,
    bool is_partial,
    char ** out_message_json) {
    if (!reader || (!text && text_bytes > 0) || ((!tokens || !token_ends) && token_count > 0) || !out_message_json) {
        return LM_EXT_STATUS_INVALID_ARGUMENT;
    }
    *out_message_json = nullptr;
    return without_exceptions([&] {
        common_chat_input answer(text_bytes > 0 ? std::string(text, text_bytes) : std::string());
        for (size_t i = 0; i < token_count; ++i) {
            mark_token(answer, reader->specials, tokens[i], i == 0 ? 0 : token_ends[i - 1], token_ends[i]);
        }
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
