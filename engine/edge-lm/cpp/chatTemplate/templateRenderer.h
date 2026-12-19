#pragma once

#include "templateJson.h"
#include <filesystem>

#include <memory>
#include <string>

namespace anet_edge_lm::chat_template
{

class TemplateRenderer
{
public:
    using Json = TemplateJson;

    TemplateRenderer();
    ~TemplateRenderer();
    TemplateRenderer(TemplateRenderer&&) noexcept;
    TemplateRenderer& operator=(TemplateRenderer&&) noexcept;
    TemplateRenderer(TemplateRenderer const&) = delete;
    TemplateRenderer& operator=(TemplateRenderer const&) = delete;

    void load(std::filesystem::path const& templatePath);
    std::string render(Json const& data) const;
    bool expectsContentBlocks() const noexcept;
    bool supportsDeveloperRole() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> mImpl;
};

} // namespace anet_edge_lm::chat_template
