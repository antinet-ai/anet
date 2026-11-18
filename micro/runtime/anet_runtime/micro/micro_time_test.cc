#include "anet_runtime/micro/micro_time.h"

#include "anet_runtime/micro/testing/micro_test_v2.h"

TEST(MicroTimeTest, TestBasicTimerFunctionality) {
  const uint32_t ticks_per_second = anet_runtime::ticks_per_second();

  // If the platform does not implement a timer, skip the test.
  if (ticks_per_second == 0) {
    return;
  }

  const auto start_time = anet_runtime::GetCurrentTimeTicks();

  // HARDENING: Increase retries to handle fast CPUs on platforms with low
  // timer resolution (e.g., Windows ~15ms). 100 million iterations guarantees
  // the loop exceeds the duration of a single tick.
  constexpr int kMaxRetries = 100000000;

  for (int i = 0; i < kMaxRetries; i++) {
    if (anet_runtime::GetCurrentTimeTicks() != start_time) {
      break;
    }
  }

  // Verify that time has actually advanced.
  EXPECT_GT(anet_runtime::GetCurrentTimeTicks(), start_time);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
