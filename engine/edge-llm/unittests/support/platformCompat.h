#pragma once

#include <cstdlib>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace anet_edge_llm
{
namespace test
{

inline int processId() noexcept
{
#if defined(_WIN32)
    return _getpid();
#else
    return getpid();
#endif
}

inline void setEnv(char const* name, char const* value) noexcept
{
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

//! Windows removes a variable by assigning it an empty value.
inline void unsetEnv(char const* name) noexcept
{
#if defined(_WIN32)
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

} // namespace test
} // namespace anet_edge_llm
