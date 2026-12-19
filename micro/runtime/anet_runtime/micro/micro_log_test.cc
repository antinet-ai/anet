#include "anet_runtime/micro/micro_log.h"

#include <cstddef>
#include <cstring>

#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace {

#if !defined(ANET_RUNTIME_STRIP_ERROR_STRINGS)
constexpr int kMaxBufferSize = 128;
const char* kFormat = "%2d%6.2f%#5x%5s";
const char* kExpect = "42 42.42 0x42 \"42\"";
#endif  // !defined(ANET_RUNTIME_STRIP_ERROR_STRINGS)

}  // namespace

#if !defined(ANET_RUNTIME_STRIP_ERROR_STRINGS)

TEST(MicroLogTest, MicroPrintfTest) {
  MicroPrintf("Integer 42: %d", 42);
  MicroPrintf("Float 42.42: %2.2f", 42.42);
  MicroPrintf("String \"Hello World!\": %s", "\"Hello World!\"");
  MicroPrintf("Badly-formed format string %");
  MicroPrintf("Another %# badly-formed %% format string");
}

TEST(MicroLogTest, MicroSnprintf) {
  char buffer[kMaxBufferSize];
  buffer[0] = '\0';
  size_t result =
      MicroSnprintf(buffer, kMaxBufferSize, kFormat, 42, 42.42, 0x42, "\"42\"");
  EXPECT_EQ(result, strlen(buffer));
  EXPECT_STREQ(kExpect, buffer);
}

#endif  // !defined(ANET_RUNTIME_STRIP_ERROR_STRINGS)

ANET_RUNTIME_MICRO_TESTS_MAIN
