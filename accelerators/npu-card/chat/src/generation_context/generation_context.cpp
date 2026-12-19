/**
 * @file generation_context.cpp
 * @brief Generation Context implementation
 **/

#include "generation_context/generation_context.hpp"

#include <chrono>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>

#include <anet_accel/generative/llm/llm.hpp>
#include <anet_accel/anet_accel_rt_defaults.hpp>
#include <anet_accel/vdevice.hpp>
#include <nlohmann/json.hpp>

#include "config/static_config.hpp"
#include "utils/log.hpp"
#include "utils/json_utils.hpp"

using namespace std::string_literals;

namespace anet_card_chat
{

LLMWrapper::LLMWrapper(anet_accel_rt::generative::LLM &&llm) : m_llm(std::move(llm)) {}

anet_accel_rt::generative::LLM &LLMWrapper::operator*() { return m_llm; }

anet_accel_rt::generative::LLM *LLMWrapper::operator->() { return &m_llm; }

GenerationContext::GenerationContext() = default;

GenerationContext::GenerationContext(std::optional<std::string> vdevice_group_id)
    : m_vdevice_group_id(std::move(vdevice_group_id))
{}

void GenerationContext::load_model(const std::string &model_name, anet_accel_rt::MemoryView model,
    std::optional<std::chrono::seconds> keep_alive)
{
    m_model_name = model_name;
    m_last_generation = std::chrono::steady_clock::now();
    if (keep_alive && (!m_keep_alive || *keep_alive < *m_keep_alive)) {
        m_keep_alive_shortened.notify_one();
    }
    m_keep_alive = keep_alive;

    const bool model_changed = (model.data() != m_last_model.data()) || (model.size() != m_last_model.size());
    if (model_changed) {
        log_info("GenerationThread", "loading model '" + m_model_name + "'");
        m_llm.reset();
        // we would like to share the VDevice in the future but it's not supported yet
        m_vdevice.reset();

        m_last_model = model;
        auto vdevice_params = anet_accel_rt::AnetAccelRTDefaults::get_vdevice_params();
        if (m_vdevice_group_id) {
            vdevice_params.group_id = m_vdevice_group_id->c_str();
        }
        m_vdevice = anet_accel_rt::VDevice::create_shared(vdevice_params).expect("Failed to create VDevice");
        auto llm_params = anet_accel_rt::generative::LLMParams();
        const auto set_status = llm_params.set_model_buffer(m_last_model);
        if (set_status != ANET_ACCEL_SUCCESS) {
            throw anet_accel_rt::anet_accel_rt_error(set_status, "Failed to give the model from memory");
        }
        m_llm = std::make_unique<LLMWrapper>(anet_accel_rt::generative::LLM::create(m_vdevice, llm_params).expect("Failed to create LLM"));

        const auto chat_template = (*m_llm)->prompt_template().expect("Failed to get prompt template");
        m_tool_call_parser.emplace(chat_template);
        // A template that cannot be probed refuses the model instead of guessing its tool support.
        const auto supports_tools = ToolCallParser::does_template_support_tools(chat_template);
        if (!supports_tools.has_value()) {
            throw anet_accel_rt::anet_accel_rt_error(ANET_ACCEL_INVALID_ARGUMENT,
                "The model's chat template could not be probed for tool support");
        }
        m_supports_tools = *supports_tools;

        log_info("GenerationThread", "Finished loading model '" + m_model_name + "'");
    }
}

const ToolCallParser &GenerationContext::tool_call_parser() const { return *m_tool_call_parser; }

bool GenerationContext::supports_tools() const { return m_supports_tools; }

void GenerationContext::clear_llm_context()
{
    const auto status = (*m_llm)->clear_context();
    if (status != ANET_ACCEL_SUCCESS) {
        throw anet_accel_rt::anet_accel_rt_error(status, "Failed to clear context");
    }
}

anet_accel_rt::generative::LLMGeneratorCompletion GenerationContext::generate_one(const Generation &params)
{
    log_info("GenerationThread", "got prompt");

    load_model(params.model_name, params.model, params.keep_alive);

    // Tools are only legal on a fresh context, so their presence forces a full re-send of history.
    if (!params.tools_json_strings.empty()) {
        clear_llm_context();
        log_info("GenerationThread", "Tools present, clearing context and sending " + std::to_string(params.prompt_json_strings.size()) + " messages with " + std::to_string(params.tools_json_strings.size()) + " tools");
        auto generator_completion =
            (*m_llm)
                ->generate(params.generator_params, params.prompt_json_strings, params.tools_json_strings)
                .expect("Failed to generate");
        m_conversation_history = params.prompt_json_strings;
        return generator_completion;
    }

    // Check if this is a continuation of the previous conversation
    // by checking if the new messages start with the cached history as a prefix
    std::vector<std::string> messages_to_send;
    const auto continuation = continuation_messages(m_conversation_history, params.prompt_json_strings, false);
    if (continuation) {
        messages_to_send = *continuation;
        log_info("GenerationThread", "Continuation detected, sending " + std::to_string(messages_to_send.size()) + " new messages");
    } else {
        clear_llm_context();
        messages_to_send = params.prompt_json_strings;
        log_info("GenerationThread", "New conversation, clearing context and sending " + std::to_string(messages_to_send.size()) + " messages");
    }

    auto generator_completion =
        (*m_llm)->generate(params.generator_params, messages_to_send).expect("Failed to generate");

    // Update conversation history with the full conversation (not just diff)
    m_conversation_history = params.prompt_json_strings;

    return generator_completion;
}

void GenerationContext::start_fresh(const std::string &template_settings_json)
{
    if (!m_llm) {
        throw anet_accel_rt::anet_accel_rt_error(ANET_ACCEL_UNINITIALIZED, "LLM not loaded");
    }
    clear_llm_context();
    m_conversation_history.clear();
    const auto status = (*m_llm)->set_chat_template_kwargs(template_settings_json);
    if (status != ANET_ACCEL_SUCCESS) {
        throw anet_accel_rt::anet_accel_rt_error(status, "Failed to set the template settings");
    }
}

size_t GenerationContext::context_usage()
{
    if (!m_llm) {
        throw anet_accel_rt::anet_accel_rt_error(ANET_ACCEL_UNINITIALIZED, "LLM not loaded");
    }
    return (*m_llm)->get_context_usage_size().expect("Failed to read the context usage");
}

std::optional<std::vector<std::string>> GenerationContext::continuation_messages(
    const std::vector<std::string> &history, const std::vector<std::string> &prompt, bool has_tools)
{
    const bool is_continuation = !has_tools && (prompt.size() > history.size()) &&
        std::equal(history.begin(), history.end(), prompt.begin());
    if (!is_continuation) {
        return std::nullopt;
    }
    return std::vector<std::string>(prompt.begin() + static_cast<std::ptrdiff_t>(history.size()), prompt.end());
}

void GenerationContext::append_assistant_message(const std::string &content,
    const std::vector<ToolCall> &tool_calls)
{
    nlohmann::json message = {{"role", "assistant"}, {"content", content}};
    if (!tool_calls.empty()) {
        auto tool_calls_json = nlohmann::json::array();
        for (const auto &tool_call : tool_calls) {
            tool_calls_json.push_back({{"function", {{"name", tool_call.name}, {"arguments", tool_call.arguments}}}});
        }
        message["tool_calls"] = std::move(tool_calls_json);
    }
    m_conversation_history.push_back(message.dump());
}

std::string GenerationContext::get_model_name() const { return m_model_name; }

std::chrono::steady_clock::time_point GenerationContext::get_expiration() const
{
    if (!m_keep_alive) {
        return std::chrono::steady_clock::time_point::max();
    }
    return m_last_generation + *m_keep_alive;
}

std::string GenerationContext::get_generation_recovery_sequence() const
{
    if (!m_llm) {
        throw anet_accel_rt::anet_accel_rt_error(ANET_ACCEL_UNINITIALIZED, "LLM not loaded");
    }
    return (*m_llm)->get_generation_recovery_sequence().expect("Failed to get generation recovery sequence");
}

anet_accel_rt::generative::LLMGeneratorParams GenerationContext::create_generator_params() const
{
    if (!m_llm) {
        throw anet_accel_rt::anet_accel_rt_error(ANET_ACCEL_UNINITIALIZED, "LLM not loaded");
    }
    return (*m_llm)->create_generator_params().expect("Failed to create generator params");
}

void GenerationContext::reset()
{
    log_info("generation_context", "reset issued");
    m_model_name = "";
    m_last_model = anet_accel_rt::MemoryView();
    m_conversation_history.clear();
    m_keep_alive = std::nullopt;
    m_supports_tools = false;
    m_tool_call_parser.reset();
    m_llm.reset();
    m_vdevice.reset();
}

ExpiryWaitStatus GenerationContext::wait_expiry(std::unique_lock<std::mutex> &lock)
{
    auto expiration = get_expiration();
    while (true) {
        const auto status = m_keep_alive_shortened.wait_until(lock, expiration);
        if (m_stop_flag) {
            log_info("generation_context", "stop received");
            return ExpiryWaitStatus::STOP;
        }
        expiration = get_expiration();
        // cv is notified -> we simply update the new expiration time
        if (status == std::cv_status::no_timeout) {
            log_info("generation_context", "got notified");
            continue;
        }
        log_info("generation_context", "timeout expired");
        assert(status == std::cv_status::timeout);
        // timeout reached -> check if we expired
        const auto now = std::chrono::steady_clock::now();
        if (now >= expiration) {
            return ExpiryWaitStatus::SUCCESS;
        }
    }
}

void GenerationContext::stop()
{
    m_stop_flag = true;
    m_keep_alive_shortened.notify_one();
}

} // namespace anet_card_chat
