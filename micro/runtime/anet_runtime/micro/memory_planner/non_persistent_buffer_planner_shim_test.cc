#include "anet_runtime/micro/memory_planner/non_persistent_buffer_planner_shim.h"

#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace {
constexpr int32_t kBufferCnt = 2;
constexpr int32_t kBuffer0Offset = 0;
constexpr int32_t kBuffer1Offset = 10;

// Our c++ convention disallow us to use designated initializers which would
// have simplify the below code to a more readable kBufferPlan = {
//   .buffer_count = 2,
//   .buffer_plan_entries = {
//       [0] = { .offset = 0 },
//       [1] = { .offset = 10}
//   }
// };
anet_runtime::BufferPlan* CreateBufferPlan() {
  // Some targets do not support dynamic memory (i.e., no malloc or new), thus,
  // the test need to place non-transitent memories in static variables. This is
  // safe because tests are guarateed to run serially.
  alignas(anet_runtime::BufferPlan) static int8_t
      buffer_plan_buffer[anet_runtime::SizeOfBufferPlan(kBufferCnt)];
  anet_runtime::BufferPlan* buffer_plan_ptr =
      new (buffer_plan_buffer) anet_runtime::BufferPlan();
  buffer_plan_ptr->buffer_count = kBufferCnt;
  buffer_plan_ptr->buffer_plan_entries[0].offset = kBuffer0Offset;
  buffer_plan_ptr->buffer_plan_entries[1].offset = kBuffer1Offset;
  return buffer_plan_ptr;
}

}  // namespace

TEST(NonPersistentBufferPlannerShimTest, TestGetOffsetForBuffer) {
  anet_runtime::NonPersistentMemoryPlannerShim planner(CreateBufferPlan());

  int offset0 = -1;
  EXPECT_EQ(kAnetRuntimeOk, planner.GetOffsetForBuffer(0, &offset0));
  EXPECT_EQ(kBuffer0Offset, offset0);

  int offset1 = -1;
  EXPECT_EQ(kAnetRuntimeOk, planner.GetOffsetForBuffer(1, &offset1));
  EXPECT_EQ(kBuffer1Offset, offset1);
}

TEST(NonPersistentBufferPlannerShimTest, TestErrorGetOffsetForBuffer) {
  anet_runtime::NonPersistentMemoryPlannerShim planner(CreateBufferPlan());

  int offset = -1;
  EXPECT_EQ(kAnetRuntimeError, planner.GetOffsetForBuffer(kBufferCnt, &offset));
}

TEST(NonPersistentBufferPlannerShimTest, TestAddBufferSuccess) {
  anet_runtime::NonPersistentMemoryPlannerShim planner(CreateBufferPlan());

  EXPECT_EQ(kAnetRuntimeOk, planner.AddBuffer(/*size=*/10,
                                         /*first_time_used=*/0,
                                         /*last_time_used=*/1));
  EXPECT_EQ(kAnetRuntimeOk, planner.AddBuffer(/*size=*/20,
                                         /*first_time_used=*/0,
                                         /*last_time_used=*/1));
}

TEST(NonPersistentBufferPlannerShimTest, TestAddBufferFailWhenExceedRange) {
  anet_runtime::NonPersistentMemoryPlannerShim planner(CreateBufferPlan());

  EXPECT_EQ(kAnetRuntimeOk, planner.AddBuffer(/*size=*/10,
                                         /*first_time_used=*/0,
                                         /*last_time_used=*/1));
  EXPECT_EQ(kAnetRuntimeOk, planner.AddBuffer(/*size=*/20,
                                         /*first_time_used=*/0,
                                         /*last_time_used=*/1));
  EXPECT_EQ(kAnetRuntimeError,
            planner.AddBuffer(/*size=*/10,
                              /*first_time_used=*/0, /*last_time_used=*/1));
}

TEST(NonPersistentBufferPlannerShimTest, TestBasics) {
  anet_runtime::NonPersistentMemoryPlannerShim planner(CreateBufferPlan());

  EXPECT_EQ(static_cast<size_t>(0), planner.GetMaximumMemorySize());
}

ANET_RUNTIME_MICRO_TESTS_MAIN
