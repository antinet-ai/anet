#include "anet_runtime/micro/micro_log.h"

#include <cstdarg>
#include <cstdint>

#if !defined(ANET_RUNTIME_STRIP_ERROR_STRINGS)
#include "anet_runtime/micro/debug_log.h"
#endif

#if !defined(ANET_RUNTIME_STRIP_ERROR_STRINGS)
namespace {

void VDebugLog(const char* format, ...) {
  va_list args;
  va_start(args, format);
  DebugLog(format, args);
  va_end(args);
}

}  // namespace

void VMicroPrintf(const char* format, va_list args) {
  DebugLog(format, args);
  // TODO(b/290051015): remove "\r\n"
  VDebugLog("\r\n");
}

void MicroPrintf(const char* format, ...) {
  va_list args;
  va_start(args, format);
  VMicroPrintf(format, args);
  va_end(args);
}

int MicroSnprintf(char* buffer, size_t buf_size, const char* format, ...) {
  va_list args;
  va_start(args, format);
  int result = MicroVsnprintf(buffer, buf_size, format, args);
  va_end(args);
  return result;
}

int MicroVsnprintf(char* buffer, size_t buf_size, const char* format,
                   va_list vlist) {
  return DebugVsnprintf(buffer, buf_size, format, vlist);
}
#endif  // !defined(ANET_RUNTIME_STRIP_ERROR_STRINGS)
