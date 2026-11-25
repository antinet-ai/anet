#pragma once

#include <string>

namespace anet_edge_llm
{
namespace version
{

//! Runtime version string in format major.minor.patch.build
inline constexpr char const* kRUNTIME_VERSION = "0.12.0";

//! Check if model version matches runtime version
//! @param modelVersion Version string from model's config.json
//! @return True if versions match, false otherwise
//! @note Logs warning if versions don't match or have invalid format
bool checkVersion(std::string const& modelVersion) noexcept;

} // namespace version
} // namespace anet_edge_llm
