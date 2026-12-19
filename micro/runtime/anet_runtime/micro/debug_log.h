#ifndef ANET_RUNTIME_MICRO_DEBUG_LOG_H_
#define ANET_RUNTIME_MICRO_DEBUG_LOG_H_

#ifdef __cplusplus
#include <cstdarg>
#include <cstddef>
#else
#include <stdarg.h>
#include <stddef.h>
#endif  // __cplusplus

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// These functions should be implemented by each target platform, and provide a
// way for strings to be output to some text stream. For more information, see
// the anet_runtime/micro/debug_log.cc file.  These functions should support
// standard C/C++ stdio style formatting operations.
void DebugLog(const char* format, va_list args);
int DebugVsnprintf(char* buffer, size_t buf_size, const char* format,
                   va_list vlist);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // ANET_RUNTIME_MICRO_DEBUG_LOG_H_
