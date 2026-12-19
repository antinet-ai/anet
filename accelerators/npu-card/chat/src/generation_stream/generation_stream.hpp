/**
 * @file generation_stream.hpp
 * @brief One generation as a stream of events: pieces of text as they become safe to show, then
 *        the final part with the tool calls parsed from the whole answer (specs/0093 CCI-3).
 **/

#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

#include <anet_accel/generative/llm/llm.hpp>

#include "generation_context/generation_context.hpp"
#include "tool_parsers/tool_call_parser.hpp"

namespace anet_card_chat
{

inline std::string strip_eos_suffix(const std::string &text, const std::string &eos_token)
{
    if (!eos_token.empty() && text.size() >= eos_token.size() &&
        text.compare(text.size() - eos_token.size(), eos_token.size(), eos_token) == 0) {
        return text.substr(0, text.size() - eos_token.size());
    }
    return text;
}

struct GenerationEvent {
    enum class Kind {
        // Text safe to show now.
        PIECE,
        // The end: the text held back until now, the tool calls, why it ended and the tokens read.
        FINAL
    };
    Kind kind = Kind::PIECE;
    std::string text;
    std::vector<ToolCall> tool_calls;
    std::string finished_reason;
    uint64_t tokens = 0;
};

class GenerationStream
{
public:
    GenerationStream(SyncGenerationContext::handle &&generation_context,
        anet_accel_rt::generative::LLMGeneratorCompletion &&generator_completion, const std::string &eos_token,
        const ToolCallParser &tool_call_parser, const bool tools_requested);

    // The next event; false once the final event was given.
    bool next(GenerationEvent &event);

    // The tokens the card's context holds now.
    size_t context_usage();

    // Stops the generation on the card; the next event is the final one.
    void abort();

private:
    // Returns the portion of m_pending_text that is safe to stream now, holding back the trailing
    // bytes that could still be the start of a tool-call prefix. Once the prefix is seen, all
    // further text is buffered (returns empty) until end-of-generation.
    std::string take_streamable_text();

    // Returns the parsed non-tool content that has not yet been streamed, so the final event can
    // flush the held-back tail of a normal response without re-sending already-streamed text.
    std::string residual_streamable_content(const std::string &parsed_content) const;

    SyncGenerationContext::handle m_generation_context;
    anet_accel_rt::generative::LLMGeneratorCompletion m_generator_completion;

    uint64_t m_count;
    bool m_done;
    std::string m_response_text; // Accumulate full response for history
    std::string m_eos_token;     // EOS token to strip from responses

    // Non-owning: the moved generation-context lock-handle keeps the context and its parser alive for
    // this stream's lifetime.
    const ToolCallParser *m_tool_call_parser;
    bool m_tools_requested;           // Tool-call holdback and parsing engage only when tools were requested
    std::string m_pending_text;       // Text accumulated but not yet streamed (delimiter holdback)
    std::string m_streamed_content;   // Non-tool text already streamed to the client
    bool m_buffering_tool_call;       // True once the tool-call prefix has been seen
};

} // namespace anet_card_chat
