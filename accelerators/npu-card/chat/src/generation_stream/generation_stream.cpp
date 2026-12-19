/**
 * @file generation_stream.cpp
 * @brief Implementation of GenerationStream
 **/

#include "generation_stream/generation_stream.hpp"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include <anet_accel/generative/llm/llm.hpp>

namespace anet_card_chat
{

GenerationStream::GenerationStream(SyncGenerationContext::handle &&generation_context,
    anet_accel_rt::generative::LLMGeneratorCompletion &&generator_completion, const std::string &eos_token,
    const ToolCallParser &tool_call_parser, const bool tools_requested)
    : m_generation_context(std::move(generation_context)), m_generator_completion(std::move(generator_completion)),
      m_count(0ULL), m_done(false), m_response_text(), m_eos_token(eos_token), m_tool_call_parser(&tool_call_parser),
      m_tools_requested(tools_requested), m_pending_text(), m_streamed_content(), m_buffering_tool_call(false)
{}

std::string GenerationStream::residual_streamable_content(const std::string &parsed_content) const
{
    // parsed_content is the full non-tool text; m_streamed_content is what already went out
    // token-by-token. Emit only the part beyond the already-streamed prefix. The parser trims the
    // content, so already-streamed leading whitespace may not be a literal prefix of parsed_content;
    // align on the largest streamed prefix that parsed_content still begins with.
    size_t streamed = m_streamed_content.size();
    while ((streamed > 0) && (0 != parsed_content.compare(0, streamed, m_streamed_content, 0, streamed))) {
        --streamed;
    }
    return parsed_content.substr(std::min(streamed, parsed_content.size()));
}

std::string GenerationStream::take_streamable_text()
{
    if (m_buffering_tool_call) {
        return "";
    }

    // Tool calls can only occur when tools were requested. With no marker, take_streamable_text holds
    // back nothing, so plain generation streams verbatim and the final event stays empty.
    const auto call_start = m_tools_requested ? m_tool_call_parser->tool_call_start_marker() : std::string();
    if (!call_start.empty()) {
        const auto call_start_pos = m_pending_text.find(call_start);
        if (std::string::npos != call_start_pos) {
            // Opener seen: stream the leading content, buffer everything from the opener onward.
            m_buffering_tool_call = true;
            return m_pending_text.substr(0, call_start_pos);
        }
        // Hold back a tail that could be the start of a split opener so it never leaks.
        if (m_pending_text.size() <= call_start.size()) {
            return "";
        }
        const auto safe_len = m_pending_text.size() - call_start.size();
        auto streamable = m_pending_text.substr(0, safe_len);
        m_pending_text.erase(0, safe_len);
        return streamable;
    }

    auto streamable = std::move(m_pending_text);
    m_pending_text.clear();
    return streamable;
}

size_t GenerationStream::context_usage() { return m_generation_context->context_usage(); }

void GenerationStream::abort()
{
    const auto status = m_generator_completion.abort();
    if (status != ANET_ACCEL_SUCCESS) {
        throw anet_accel_rt::anet_accel_rt_error(status, "Failed to stop the generation");
    }
}

bool GenerationStream::next(GenerationEvent &event)
{
    using GenerationStatus = anet_accel_rt::generative::LLMGeneratorCompletion::Status;

    if (m_done) {
        return false;
    }
    // Buffered tool-call bodies can hold back many tokens before anything is streamable. Loop on the
    // generator instead of recursing so a long buffered body cannot overflow the stack.
    std::string streamable;
    bool is_last_token = false;
    bool encountered_max_tokens = false;
    while (true) {
        std::string token = m_generator_completion.read().expect("read failed!");

        // check status immediately after read to see if it's the last one
        const auto generation_status = m_generator_completion.generation_status();
        is_last_token = (generation_status != GenerationStatus::GENERATING);
        encountered_max_tokens = (generation_status == GenerationStatus::MAX_TOKENS_REACHED);
        if (is_last_token) {
            break;
        }

        m_response_text += token;
        m_pending_text += token;
        ++m_count;

        // Strip EOS token from token if present, then hold back any potential tool-call prefix.
        streamable = strip_eos_suffix(take_streamable_text(), m_eos_token);
        if (!streamable.empty()) {
            break;
        }
    }

    if (is_last_token) {
        m_done = true;
        // Without tools, every token was already streamed verbatim, so the final event carries no
        // text. With tools, the residual that was never streamed is exactly the parsed non-tool
        // content beyond what already went out, so a normal answer keeps its full text and a
        // tool-call answer leaks no wrapper text.
        const auto stripped_response = strip_eos_suffix(m_response_text, m_eos_token);
        ToolCallParseResult parse_result;
        std::string final_content;
        if (m_tools_requested) {
            parse_result = m_tool_call_parser->parse(stripped_response);
            final_content = residual_streamable_content(parse_result.content);
            m_generation_context->append_assistant_message(parse_result.content, parse_result.tool_calls);
        } else {
            m_generation_context->append_assistant_message(stripped_response);
        }
        event.kind = GenerationEvent::Kind::FINAL;
        event.text = std::move(final_content);
        event.tool_calls = std::move(parse_result.tool_calls);
        event.finished_reason = encountered_max_tokens ? GenerationContext::GenerationFinishedReason::LENGTH
                                                       : GenerationContext::GenerationFinishedReason::STOP;
        event.tokens = m_count;
        return true;
    }

    m_streamed_content += streamable;
    event.kind = GenerationEvent::Kind::PIECE;
    event.text = std::move(streamable);
    event.tool_calls.clear();
    event.finished_reason.clear();
    event.tokens = m_count;
    return true;
}

} // namespace anet_card_chat
