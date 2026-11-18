#include "anet_runtime/micro/testing/micro_test.h"

ANET_RUNTIME_MICRO_TESTS_BEGIN

ANET_RUNTIME_MICRO_TEST(ArgumentsExecutedOnlyOnce) {
  float count = 0.;
  // Make sure either argument is executed once after macro expansion.
  ANET_RUNTIME_MICRO_EXPECT_NEAR(0, count++, 0.1f);
  ANET_RUNTIME_MICRO_EXPECT_NEAR(1, count++, 0.1f);
  ANET_RUNTIME_MICRO_EXPECT_NEAR(count++, 2, 0.1f);
  ANET_RUNTIME_MICRO_EXPECT_NEAR(count++, 3, 0.1f);
}

ANET_RUNTIME_MICRO_TEST(TestExpectEQ) {
  // test ANET_RUNTIME_EXPECT_EQ for expected behavior
  double a = 2.1;
  ANET_RUNTIME_MICRO_EXPECT_EQ(0, 0);
  ANET_RUNTIME_MICRO_EXPECT_EQ(true, true);
  ANET_RUNTIME_MICRO_EXPECT_EQ(false, false);
  ANET_RUNTIME_MICRO_EXPECT_EQ(2.1, a);
  ANET_RUNTIME_MICRO_EXPECT_EQ(1.0, true);
  ANET_RUNTIME_MICRO_EXPECT_EQ(1.0, 1);
}

ANET_RUNTIME_MICRO_TEST(TestExpectNE) {
  // test ANET_RUNTIME_EXPECT_NE for expected behavior
  float b = 2.1f;
  double a = 2.1;
  ANET_RUNTIME_MICRO_EXPECT_NE(0, 1);
  ANET_RUNTIME_MICRO_EXPECT_NE(true, false);
  ANET_RUNTIME_MICRO_EXPECT_NE(2.10005f, b);
  ANET_RUNTIME_MICRO_EXPECT_NE(2.2, a);
}

ANET_RUNTIME_MICRO_TESTS_END
