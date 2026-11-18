#include "anet_runtime/micro/examples/person_detection/detection_responder.h"

#include "anet_runtime/micro/testing/micro_test_v2.h"

TEST(DetectionResponderTest, TestCallability) {
  // This will have external side-effects (like printing to the debug console
  // or lighting an LED) that are hard to observe, so the most we can do is
  // make sure the call doesn't crash.
  RespondToDetection(-100, 100);
  RespondToDetection(100, 50);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
