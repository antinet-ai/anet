#pragma once

#include "runtime/llmRuntimeUtils.h"

#include <filesystem>
#include <memory>
#include <string>

namespace anet_edge_llm::chat_template
{

class ChatTemplate
{
public:
    struct Options
    {
        bool applyTemplate{true};
        bool addGenerationPrompt{true};
        bool enableThinking{false};
        std::string reasoningEffort;
        std::vector<rt::ToolDefinition> tools;
        rt::ToolChoice toolChoice;
        bool parallelToolCalls{true};
    };

    ChatTemplate();
    ~ChatTemplate();
    ChatTemplate(ChatTemplate&&) noexcept;
    ChatTemplate& operator=(ChatTemplate&&) noexcept;
    ChatTemplate(ChatTemplate const&) = delete;
    ChatTemplate& operator=(ChatTemplate const&) = delete;

    /*! Translate the runtime request controls into renderer options. */
    static Options optionsFrom(rt::LLMGenerationRequest const& request);

    /*! Load the provider Jinja templates or an explicit native-renderer marker. */
    bool load(std::filesystem::path const& modelDir, std::string bosToken = {}, std::string eosToken = {});

    /*! Render one structured conversation. */
    bool apply(rt::LLMGenerationRequest::Request const& request,
        rt::LLMGenerationRequest::FormattedRequest& formattedRequest, Options const& options) const;

    bool isLoaded() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> mImpl;
};

} // namespace anet_edge_llm::chat_template
