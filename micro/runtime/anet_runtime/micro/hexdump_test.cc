#include "anet_runtime/micro/hexdump.h"

#include <array>
#include <cstdint>

#include "anet_runtime/micro/span.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

constexpr anet_runtime::Span<const char> input{
    "This is an input string for testing."};

const anet_runtime::Span<const uint8_t> region{
    reinterpret_cast<const uint8_t*>(input.data()), input.size()};

// clang-format off
constexpr anet_runtime::Span<const char> expected{
    "00000000: 54 68 69 73 20 69 73 20  61 6E 20 69 6E 70 75 74  This is an input\n"
    "00000001: 20 73 74 72 69 6E 67 20  66 6F 72 20 74 65 73 74   string for test\n"
    "00000002: 69 6E 67 2E 00                                    ing..\n"};
// clang-format on

// String literals have null terminators, but don't expect a null terminator
// in the hexdump output.
constexpr anet_runtime::Span<const char> expected_no_null{expected.data(),
                                                    expected.size() - 1};

TEST(HexdumpTest, TestOutputToBuffer) {
  // Allocate a buffer with an arbitrary amount of extra room so the test has
  // the possibility of failing if hexdump mishandles the extra space.
  std::array<char, expected.size() + 10> buffer;

  anet_runtime::Span<char> output = anet_runtime::hexdump(region, buffer);
  EXPECT_EQ(output, expected_no_null);
}

TEST(HexdumpTest, TestOutputToDebugLog) {
  // There's no easy way to verify DebugLog output; however, test it anyhow to
  // catch an outright crash, and so the output appears in the log should
  // someone wish to examine it.
  anet_runtime::hexdump(region);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
