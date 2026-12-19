#include "anet_runtime/micro/debug_log.h"

#include <chre.h>

#ifndef ANET_RUNTIME_STRIP_ERROR_STRINGS
#include "eyalroz_printf/src/printf/printf.h"
#endif

extern "C" void DebugLog(const char* format, va_list args) {
#ifndef ANET_RUNTIME_STRIP_ERROR_STRINGS
  constexpr int kMaxLogLen = 256;
  char log_buffer[kMaxLogLen];

  vsnprintf_(log_buffer, kMaxLogLen, format, args);
  chreLog(CHRE_LOG_DEBUG, "[TFL_MICRO] %s", log_buffer);
#endif
}

#ifndef ANET_RUNTIME_STRIP_ERROR_STRINGS
// Only called from MicroVsnprintf (micro_log.h)
extern "C" int DebugVsnprintf(char* buffer, size_t buf_size, const char* format,
                              va_list vlist) {
  return vsnprintf_(buffer, buf_size, format, vlist);
}
#endif
