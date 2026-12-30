#pragma once

#include <stdbool.h>
#include <stddef.h>

#include "native/include/lm.h"
#include "wrapper_utils.h"

#ifdef __cplusplus
extern "C" {
#endif

// One chat template, read for the format in which its model calls tools.
struct lm_ext_chat_format;

// Reads the answers to one rendered conversation.
struct lm_ext_chat_reader;

// vocab may be NULL. With it, a control token of the model starts and ends a call, and text that
// only spells one does not.
lm_ext_status lm_ext_chat_format_init(
    const struct lm_vocab * vocab,
    const char * template_source,
    const char * bos_token,
    const char * eos_token,
    struct lm_ext_chat_format ** out_format);

void lm_ext_chat_format_free(struct lm_ext_chat_format * format);

// The efforts the template tells apart and those it refuses, as levels and refused.
lm_ext_status lm_ext_chat_format_efforts(
    const struct lm_ext_chat_format * format,
    char ** out_efforts_json);

// Renders a conversation with its tools. request_json holds messages, tools, tool_choice,
// parallel_tool_calls, enable_thinking, template_variables, time, the seconds since 1970 that the
// template takes for the present. With continue_last_message, false when left out, the generation
// prompt holds the last message, an assistant's, as the model would have written it. The result holds
// the prompt, the formats it reads the time in, whether the model thinks and what starts and ends
// its thinking, and the grammar of the calls with its triggers. A grammar that is not lazy holds from the
// answer's first token; where it scans, it takes any text until a trigger. out_reader reads the
// answers to the conversation.
lm_ext_status lm_ext_chat_format_render(
    const struct lm_ext_chat_format * format,
    const char * request_json,
    char ** out_rendered_json,
    struct lm_ext_chat_reader ** out_reader);

void lm_ext_chat_reader_free(struct lm_ext_chat_reader * reader);

// Reads the answer text so far, or the whole answer when is_partial is false. Token i of the
// answer ends at byte token_ends[i] of its text. The result holds content, reasoning_content and
// tool_calls.
lm_ext_status lm_ext_chat_reader_read(
    const struct lm_ext_chat_reader * reader,
    const char * text,
    size_t text_bytes,
    const lm_token * tokens,
    const size_t * token_ends,
    size_t token_count,
    bool is_partial,
    char ** out_message_json);

// lm_sampler_apply for a grammar, whose checks throw.
lm_ext_status lm_ext_sampler_apply(
    struct lm_sampler * sampler,
    struct lm_token_data_array * candidates);

#ifdef __cplusplus
}
#endif
