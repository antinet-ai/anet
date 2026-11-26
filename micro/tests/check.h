#ifndef ANET_MICRO_TESTS_CHECK_H
#define ANET_MICRO_TESTS_CHECK_H

#include <cstddef>
#include <cstdint>

// The tests run on the host and on a microcontroller with no operating system, so they use this
// small harness instead of a framework that needs a heap or exceptions.

// A target whose internal RAM cannot hold a large zeroed test buffer names a section in external
// RAM for it (specs/0112). Only plain zero-initialized arrays may carry it.
#if defined(ANET_MICRO_LARGE_BUFFER_SECTION)
#define ANET_MICRO_LARGE_BUFFER __attribute__((section(ANET_MICRO_LARGE_BUFFER_SECTION)))
#else
#define ANET_MICRO_LARGE_BUFFER
#endif
namespace anet_micro_test {

void RecordFailure(const char* file, int line, const char* expression);
void Print(const char* format, ...);
bool BytesEqual(const uint8_t* left, const uint8_t* right, size_t size);
void ParseHexDigest(const char* hex, uint8_t digest[32]);

}  // namespace anet_micro_test

#define ANET_CHECK(expression)                                                  \
  do {                                                                          \
    if (!(expression)) {                                                        \
      ::anet_micro_test::RecordFailure(__FILE__, __LINE__, #expression);        \
      return;                                                                   \
    }                                                                           \
  } while (0)

#endif
