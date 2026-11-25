#pragma once

#include <cstdarg>
#include <string>

namespace anet_edge_llm
{
namespace format
{

/**
 * @brief Format a string using variable arguments
 * @param format Format string
 * @param ... Variable arguments
 * @return Formatted string
 * @throws std::runtime_error If vsnprintf size mismatch occurs
 */
std::string fmtstr(char const* format, ...);

} // namespace format
} // namespace anet_edge_llm
