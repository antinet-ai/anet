#pragma once

#include "injaJson.h"
#include <filesystem>

#include <memory>
#include <string>

namespace anet_edge_llm::chat_template
{

class InjaRenderer
{
public:
    using Json = InjaJson;

    InjaRenderer();
    ~InjaRenderer();
    InjaRenderer(InjaRenderer&&) noexcept;
    InjaRenderer& operator=(InjaRenderer&&) noexcept;
    InjaRenderer(InjaRenderer const&) = delete;
    InjaRenderer& operator=(InjaRenderer const&) = delete;

    void load(std::filesystem::path const& templatePath);
    std::string render(Json const& data) const;
    bool expectsContentBlocks() const noexcept;
    bool supportsDeveloperRole() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> mImpl;
};

} // namespace anet_edge_llm::chat_template
