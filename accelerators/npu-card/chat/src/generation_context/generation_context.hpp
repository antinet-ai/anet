/**
 * @file generation_context.hpp
 * @brief Class for managing generation
 **/

#pragma once

#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include <anet_accel/generative/llm/llm.hpp>
#include <anet_accel/buffer.hpp>
#include <anet_accel/vdevice.hpp>
#include "guarded/plain_guarded.hpp"

#include "tool_parsers/tool_call_parser.hpp"

namespace anet_card_chat
{

struct Generation {
    std::string model_name;
    // The compiled model in memory, which the caller keeps alive while the model is loaded: the
    // card worker hands it the sealed copy of the verified bundle (specs/0092).
    anet_accel_rt::MemoryView model;
    std::vector<std::string> prompt_json_strings;
    anet_accel_rt::generative::LLMGeneratorParams generator_params;
    std::optional<std::chrono::seconds> keep_alive;
    std::vector<std::string> tools_json_strings;
};

// We want a unique_ptr for LLM but we can't have it so this wrapper is needed
class LLMWrapper
{
public:
    explicit LLMWrapper(anet_accel_rt::generative::LLM &&llm);

    anet_accel_rt::generative::LLM &operator*();
    anet_accel_rt::generative::LLM *operator->();

private:
    anet_accel_rt::generative::LLM m_llm;
};

enum class ExpiryWaitStatus {
    SUCCESS,
    STOP
};

class GenerationContext
{
public:
    GenerationContext();
    explicit GenerationContext(std::optional<std::string> vdevice_group_id);
    anet_accel_rt::generative::LLMGeneratorCompletion generate_one(const Generation &params);

    void append_assistant_message(const std::string &content, const std::vector<ToolCall> &tool_calls = {});

    const ToolCallParser &tool_call_parser() const;

    bool supports_tools() const;

    std::string get_model_name() const;

    std::chrono::steady_clock::time_point get_expiration() const;

    std::string get_generation_recovery_sequence() const;
    anet_accel_rt::generative::LLMGeneratorParams create_generator_params() const;

    void load_model(const std::string &model_name, anet_accel_rt::MemoryView model,
        std::optional<std::chrono::seconds> keep_alive);

    // The messages to send for `prompt` after `history` was sent: only the new ones when `prompt`
    // extends `history` and no tools are given, otherwise none, meaning the context is cleared and
    // the whole prompt is sent (specs/0093 CCI-5).
    static std::optional<std::vector<std::string>> continuation_messages(const std::vector<std::string> &history,
        const std::vector<std::string> &prompt, bool has_tools);

    // Starts the next request from a cleared context with these template settings (a JSON
    // object): the caller decides when a conversation may not continue (specs/0094 CCR-4).
    void start_fresh(const std::string &template_settings_json);

    // The tokens the card's context holds (specs/0094 CCR-3).
    size_t context_usage();
    void reset();

    ExpiryWaitStatus wait_expiry(std::unique_lock<std::mutex> &lock);

    void stop();

    struct GenerationFinishedReason {
        static constexpr const char *STOP = "stop";
        static constexpr const char *LENGTH = "length";
    };

private:
    void clear_llm_context();

    std::optional<std::string> m_vdevice_group_id;
    std::shared_ptr<anet_accel_rt::VDevice> m_vdevice;
    std::unique_ptr<LLMWrapper> m_llm;
    std::string m_model_name;
    anet_accel_rt::MemoryView m_last_model;
    std::optional<ToolCallParser> m_tool_call_parser;
    bool m_supports_tools = false;
    std::vector<std::string> m_conversation_history; // Track conversation as JSON messages
    std::chrono::steady_clock::time_point m_last_generation;
    std::optional<std::chrono::seconds> m_keep_alive;
    std::condition_variable m_keep_alive_shortened;
    bool m_stop_flag = false;
};

using SyncGenerationContext = anet_guarded::plain_guarded<GenerationContext>;

} // namespace anet_card_chat
