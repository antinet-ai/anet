/**
 * @file tool_call_parser.hpp
 * @brief Template-derived tool-call parser and shared types
 **/

#pragma once

#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace anet_card_chat
{

struct ToolCall {
    std::string name;
    nlohmann::json arguments;
};

struct ToolCallParseResult {
    std::string content;
    std::vector<ToolCall> tool_calls;
};

// Parses content and tool calls from complete model output. At construction it probes the chat
// template to learn the tool-call wrapper (throwing if the template is invalid; falling back to
// <tool_call> / bare-JSON only when a valid template renders no wrapped call). parse() is no-throw:
// anything that does not parse as a valid tool call is returned as content.
class ToolCallParser
{
public:
    explicit ToolCallParser(const std::string &chat_template);

    static std::optional<bool> does_template_support_tools(const std::string &chat_template);

    ToolCallParseResult parse(const std::string &model_output) const;

    // Literal that opens a tool call (e.g. "<tool_call>"); while streaming, a partial match is held back
    // so it never leaks as content. Empty means no wrapper to hold back.
    std::string tool_call_start_marker() const;

private:
    std::string m_call_start;
    std::string m_call_end;
};

} // namespace anet_card_chat
