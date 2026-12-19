#include "anet_runtime/micro/span.h"

#include <array>

#include "anet_runtime/micro/testing/micro_test_v2.h"

TEST(SpanTest, TestArrayInitialization) {
  int a[]{1, 2, 3};
  anet_runtime::Span<int> s{a};
  EXPECT_EQ(s.data(), a);
  EXPECT_EQ(s.size(), sizeof(a) / sizeof(int));
}

TEST(SpanTest, TestStdArrayInitialization) {
  std::array<char, 20> a;
  anet_runtime::Span<char> s{a};
  EXPECT_EQ(s.data(), a.data());
  EXPECT_EQ(s.size(), a.size());
}

TEST(SpanTest, TestEquality) {
  constexpr int a[]{1, 2, 3};
  constexpr int b[]{1, 2, 3};
  constexpr int c[]{3, 2, 1};
  anet_runtime::Span<const int> s_a{a};
  anet_runtime::Span<const int> s_b{b};
  anet_runtime::Span<const int> s_c{c};
  EXPECT_TRUE(s_a == s_b);
  EXPECT_FALSE(s_a == s_c);
}

TEST(SpanTest, TestInequality) {
  constexpr int a[]{1, 2, 3};
  constexpr int b[]{1, 2, 3};
  constexpr int c[]{3, 2, 1};
  anet_runtime::Span<const int> s_a{a};
  anet_runtime::Span<const int> s_b{b};
  anet_runtime::Span<const int> s_c{c};
  EXPECT_FALSE(s_a != s_b);
  EXPECT_TRUE(s_a != s_c);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
