#ifndef ANET_RUNTIME_MICRO_MICRO_LOG_H_
#define ANET_RUNTIME_MICRO_MICRO_LOG_H_

#if !defined(ANET_RUNTIME_STRIP_ERROR_STRINGS)
#include <cstdarg>
#include <cstddef>
// These functions can be used independent of the MicroErrorReporter to get
// printf-like functionalitys and are common to all target platforms.
void MicroPrintf(const char* format, ...);
void VMicroPrintf(const char* format, va_list args);
int MicroSnprintf(char* buffer, size_t buf_size, const char* format, ...);
int MicroVsnprintf(char* buffer, size_t buf_size, const char* format,
                   va_list vlist);
#else
// We use a #define to ensure that the strings are completely stripped, to
// prevent an unnecessary increase in the binary size.
#define MicroPrintf(...) anet_runtime::Unused(__VA_ARGS__)
#define VMicroPrintf(...) anet_runtime::Unused(__VA_ARGS__)
#define MicroSnprintf(...) anet_runtime::Unused<int>(__VA_ARGS__)
#define MicroVsnprintf(...) anet_runtime::Unused<int>(__VA_ARGS__)
#endif

namespace anet_runtime {
namespace micro {

// From
// https://stackoverflow.com/questions/23235910/variadic-unused-function-macro
template <typename... Args>
void Unused(Args&&... args) {
  (void)(sizeof...(args));
}

template <typename T, typename... Args>
T Unused(Args&&... args) {
  (void)(sizeof...(args));
  return static_cast<T>(0);
}

}  // namespace micro

using micro::Unused;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_MICRO_LOG_H_
