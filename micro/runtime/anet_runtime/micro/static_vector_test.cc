#include "anet_runtime/micro/static_vector.h"

#include "anet_runtime/micro/testing/micro_test_v2.h"

using anet_runtime::StaticVector;

TEST(StaticVectorTest, StaticVectorPushBack) {
  StaticVector<int, 4> a;
  EXPECT_EQ(a.max_size(), 4u);
  EXPECT_EQ(a.size(), 0u);

  a.push_back(1);
  EXPECT_EQ(a.size(), 1u);
  EXPECT_EQ(a[0], 1);

  a.push_back(2);
  EXPECT_EQ(a.size(), 2u);
  EXPECT_EQ(a[1], 2);

  a.push_back(3);
  EXPECT_EQ(a.size(), 3u);
  EXPECT_EQ(a[2], 3);
}

TEST(StaticVectorTest, StaticVectorInitializationPartial) {
  const StaticVector<int, 4> a{1, 2, 3};
  EXPECT_EQ(a.max_size(), 4u);
  EXPECT_EQ(a.size(), 3u);
  EXPECT_EQ(a[0], 1);
  EXPECT_EQ(a[1], 2);
  EXPECT_EQ(a[2], 3);
}

TEST(StaticVectorTest, StaticVectorInitializationFull) {
  const StaticVector b{1, 2, 3};
  EXPECT_EQ(b.max_size(), 3u);
  EXPECT_EQ(b.size(), 3UL);
}

TEST(StaticVectorTest, StaticVectorEquality) {
  const StaticVector a{1, 2, 3};
  const StaticVector b{1, 2, 3};
  EXPECT_TRUE(a == b);
  EXPECT_FALSE(a != b);
}

TEST(StaticVectorTest, StaticVectorInequality) {
  const StaticVector a{1, 2, 3};
  const StaticVector b{3, 2, 1};
  EXPECT_TRUE(a != b);
  EXPECT_FALSE(a == b);
}

TEST(StaticVectorTest, StaticVectorSizeInequality) {
  const StaticVector a{1, 2};
  const StaticVector b{1, 2, 3};
  EXPECT_TRUE(a != b);
}

TEST(StaticVectorTest, StaticVectorPartialSizeInequality) {
  const StaticVector<int, 3> a{1, 2};
  const StaticVector<int, 3> b{1, 2, 3};
  EXPECT_TRUE(a != b);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
