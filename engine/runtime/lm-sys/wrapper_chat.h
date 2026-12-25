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

lm_ext_status lm_ext_chat_format_init(
    const char * template_source,
    const char * bos_token,
    const char * eos_token,
    struct lm_ext_chat_format ** out_format);

void lm_ext_chat_format_free(struct lm_ext_chat_format * format);

// Renders a conversation with its tools. request_json holds messages, tools, tool_choice,
// parallel_tool_calls, enable_thinking, template_variables and time, the seconds since 1970 that
// the template takes for the present; the result holds the prompt, the formats it reads the time
// in, the grammar of the calls with its triggers, and what lm_ext_chat_reader_init needs.
lm_ext_status lm_ext_chat_format_render(
    const struct lm_ext_chat_format * format,
    const char * request_json,
    char ** out_rendered_json);

// Reads the answers to one rendered conversation.
struct lm_ext_chat_reader;

lm_ext_status lm_ext_chat_reader_init(
    int format_id,
    const char * generation_prompt,
    const char * parser,
    struct lm_ext_chat_reader ** out_reader);

void lm_ext_chat_reader_free(struct lm_ext_chat_reader * reader);

// Reads the answer text so far, or the whole answer when is_partial is false. The result holds
// content, reasoning_content and tool_calls.
lm_ext_status lm_ext_chat_reader_read(
    const struct lm_ext_chat_reader * reader,
    const char * text,
    size_t text_bytes,
    bool is_partial,
    char ** out_message_json);

// lm_sampler_apply for a grammar, whose checks throw.
lm_ext_status lm_ext_sampler_apply(
    struct lm_sampler * sampler,
    struct lm_token_data_array * candidates);

#ifdef __cplusplus
}
#endif
