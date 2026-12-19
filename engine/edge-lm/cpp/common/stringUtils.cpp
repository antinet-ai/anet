#include "stringUtils.h"

#include "common/checkMacros.h"
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace anet_edge_lm
{
namespace format
{
namespace
{
/**
 * @brief Format a string using va_list arguments
 * @param fmt Format string
 * @param args Variable arguments list
 * @return Formatted string
 */
std::string vformat(char const* fmt, va_list args)
{
    va_list args0;
    va_copy(args0, args);
    auto const size = vsnprintf(nullptr, 0, fmt, args0);
    va_end(args0); // Must call va_end for every va_copy
    if (size <= 0)
    {
        return "";
    }

    // Ensure that the underlying string buffer is large enough, even for
    // the null terminator
    std::string stringBuf(size + 1, char{});
    auto const size2 = std::vsnprintf(&stringBuf[0], size + 1, fmt, args);

    EDGE_LM_CHECK(size2 == size, std::string(std::strerror(errno)));
    stringBuf.resize(size);

    return stringBuf;
}
} // anonymous namespace
std::string fmtstr(char const* format, ...)
{
    va_list args;
    va_start(args, format);
    try
    {
        std::string result = vformat(format, args);
        va_end(args);
        return result;
    }
    catch (...)
    {
        va_end(args); // Ensure cleanup even on exception
        throw;
    }
}

} // namespace format
} // namespace anet_edge_lm
