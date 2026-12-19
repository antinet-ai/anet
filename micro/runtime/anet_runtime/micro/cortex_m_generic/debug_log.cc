// Implementation for the DebugLog() function that prints to the debug logger on
// an generic Cortex-M device.

#include "anet_runtime/micro/debug_log.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

#include "anet_runtime/micro/cortex_m_generic/debug_log_callback.h"

#ifndef ANET_RUNTIME_STRIP_ERROR_STRINGS
#include <stdio.h>
#endif

static DebugLogCallback debug_log_callback = nullptr;

namespace {

void InvokeDebugLogCallback(const char* s) {
  if (debug_log_callback != nullptr) {
    debug_log_callback(s);
  }
}

}  // namespace

void RegisterDebugLogCallback(void (*cb)(const char* s)) {
  debug_log_callback = cb;
}

void DebugLog(const char* format, va_list args) {
#ifndef ANET_RUNTIME_STRIP_ERROR_STRINGS
  constexpr int kMaxLogLen = 256;
  char log_buffer[kMaxLogLen];

  vsnprintf(log_buffer, kMaxLogLen, format, args);
  InvokeDebugLogCallback(log_buffer);
#endif
}

#ifndef ANET_RUNTIME_STRIP_ERROR_STRINGS
// Only called from MicroVsnprintf (micro_log.h)
int DebugVsnprintf(char* buffer, size_t buf_size, const char* format,
                   va_list vlist) {
  return vsnprintf(buffer, buf_size, format, vlist);
}
#endif

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus
