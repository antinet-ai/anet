#include "templateRenderer.h"

#include "templateCallbacks.h"

#include "common/inputLimits.h"

#include <algorithm>
#include <cctype>
#include "templateEngine.hpp"
#include <stdexcept>
#include <string_view>

namespace anet_edge_lm::chat_template
{
namespace
{
void validateTemplateFile(std::filesystem::path const& path)
{
    if (!std::filesystem::is_regular_file(path))
    {
        throw std::runtime_error("file does not exist: " + path.string());
    }
    if (std::filesystem::file_size(path) > limits::tokenizer::kChatTemplateFileSizeBytes)
    {
        throw std::runtime_error("chat template exceeds size limit: " + path.string());
    }
}

bool detectContentBlocks(std::string_view source)
{
    size_t offset = 0;
    while ((offset = source.find("{%", offset)) != std::string_view::npos)
    {
        auto const end = source.find("%}", offset + 2);
        if (end == std::string_view::npos)
        {
            return false;
        }

        auto statement = source.substr(offset + 2, end - offset - 2);
        auto const isDecoration
            = [](char ch) { return std::isspace(static_cast<unsigned char>(ch)) != 0 || ch == '-' || ch == '+'; };
        while (!statement.empty() && isDecoration(statement.front()))
        {
            statement.remove_prefix(1);
        }
        while (!statement.empty() && isDecoration(statement.back()))
        {
            statement.remove_suffix(1);
        }
        offset = end + 2;

        if (statement.size() < 4 || statement.substr(0, 4) != "for ")
        {
            continue;
        }
        auto const in = statement.find(" in ", 4);
        if (in == std::string_view::npos)
        {
            continue;
        }

        auto iterableView = statement.substr(in + 4);
        auto const filter = iterableView.find(" if ");
        if (filter != std::string_view::npos)
        {
            iterableView = iterableView.substr(0, filter);
        }
        std::string iterable(iterableView);
        iterable.erase(
            std::remove_if(iterable.begin(), iterable.end(), [](unsigned char ch) { return std::isspace(ch) != 0; }),
            iterable.end());
        if (iterable.find(".content") != std::string::npos || iterable.find("['content']") != std::string::npos
            || iterable.find("[\"content\"]") != std::string::npos || iterable == "content"
            || iterable.rfind("content|", 0) == 0)
        {
            return true;
        }
    }
    return false;
}
} // namespace

class TemplateRenderer::Impl
{
public:
    void load(std::filesystem::path const& templatePath)
    {
        mLoaded = false;
        validateTemplateFile(templatePath);
        mEnvironment = std::make_unique<template_engine::Environment>(templatePath.parent_path());
        mEnvironment->set_html_autoescape(false);
        mEnvironment->set_trim_blocks(true);
        mEnvironment->set_lstrip_blocks(true);
        mEnvironment->set_line_statement({});
        mEnvironment->set_search_included_templates_in_files(false);
        registerTemplateCallbacks(*mEnvironment);
        mTemplate = mEnvironment->parse_template(templatePath.filename());
        mExpectsContentBlocks = detectContentBlocks(mTemplate.content);
        mSupportsDeveloperRole = mTemplate.content.find("\"developer\"") != std::string::npos
            || mTemplate.content.find("'developer'") != std::string::npos;
        mLoaded = true;
    }

    std::string render(Json const& data) const
    {
        if (!mLoaded)
        {
            throw std::runtime_error("Provider chat template is not loaded");
        }
        return mEnvironment->render(mTemplate, data);
    }

    bool expectsContentBlocks() const noexcept
    {
        return mExpectsContentBlocks;
    }

    bool supportsDeveloperRole() const noexcept
    {
        return mSupportsDeveloperRole;
    }

private:
    std::unique_ptr<template_engine::Environment> mEnvironment;
    template_engine::Template mTemplate;
    bool mLoaded{false};
    bool mExpectsContentBlocks{false};
    bool mSupportsDeveloperRole{false};
};

TemplateRenderer::TemplateRenderer()
    : mImpl(std::make_unique<Impl>())
{
}

TemplateRenderer::~TemplateRenderer() = default;
TemplateRenderer::TemplateRenderer(TemplateRenderer&&) noexcept = default;
TemplateRenderer& TemplateRenderer::operator=(TemplateRenderer&&) noexcept = default;

void TemplateRenderer::load(std::filesystem::path const& templatePath)
{
    mImpl->load(templatePath);
}

std::string TemplateRenderer::render(Json const& data) const
{
    return mImpl->render(data);
}

bool TemplateRenderer::expectsContentBlocks() const noexcept
{
    return mImpl->expectsContentBlocks();
}

bool TemplateRenderer::supportsDeveloperRole() const noexcept
{
    return mImpl->supportsDeveloperRole();
}

} // namespace anet_edge_lm::chat_template
