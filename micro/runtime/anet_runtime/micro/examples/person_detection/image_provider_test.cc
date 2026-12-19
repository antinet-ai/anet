#include "anet_runtime/micro/examples/person_detection/image_provider.h"

#include <limits>

#include "anet_runtime/micro/examples/person_detection/model_settings.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

TEST(ImageProviderTest, TestImageProvider) {
  int8_t image_data[kMaxImageSize];
  AnetRuntimeStatus get_status =
      GetImage(kNumCols, kNumRows, kNumChannels, image_data);
  EXPECT_EQ(kAnetRuntimeOk, get_status);

  // Make sure we can read all of the returned memory locations.
  [[maybe_unused]] uint32_t total = 0;
  for (int i = 0; i < kMaxImageSize; ++i) {
    total += image_data[i];
  }
}

ANET_RUNTIME_MICRO_TESTS_MAIN
