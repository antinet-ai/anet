#include "anet_runtime/micro/arena_allocator/recording_single_arena_buffer_allocator.h"

#include <cstdint>

#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

TEST(RecordingSingleArenaBufferAllocatorTest, TestRecordsTailAllocations) {
  constexpr size_t arena_size = 1024;
  uint8_t arena[arena_size];
  anet_runtime::RecordingSingleArenaBufferAllocator allocator(arena, arena_size);

  uint8_t* result =
      allocator.AllocatePersistentBuffer(/*size=*/10, /*alignment=*/1);
  EXPECT_NE(result, nullptr);
  EXPECT_EQ(allocator.GetUsedBytes(), static_cast<size_t>(10));
  EXPECT_EQ(allocator.GetRequestedBytes(), static_cast<size_t>(10));
  EXPECT_EQ(allocator.GetAllocatedCount(), static_cast<size_t>(1));

  result = allocator.AllocatePersistentBuffer(/*size=*/20, /*alignment=*/1);
  EXPECT_NE(result, nullptr);
  EXPECT_EQ(allocator.GetUsedBytes(), static_cast<size_t>(30));
  EXPECT_EQ(allocator.GetRequestedBytes(), static_cast<size_t>(30));
  EXPECT_EQ(allocator.GetAllocatedCount(), static_cast<size_t>(2));
}

TEST(RecordingSingleArenaBufferAllocatorTest,
     TestRecordsMisalignedTailAllocations) {
  constexpr size_t arena_size = 1024;
  uint8_t arena[arena_size];
  anet_runtime::RecordingSingleArenaBufferAllocator allocator(arena, arena_size);

  uint8_t* result =
      allocator.AllocatePersistentBuffer(/*size=*/10, /*alignment=*/12);
  EXPECT_NE(result, nullptr);
  // Validate used bytes in 8 byte range that can included alignment of 12:
  EXPECT_GE(allocator.GetUsedBytes(), static_cast<size_t>(10));
  EXPECT_LE(allocator.GetUsedBytes(), static_cast<size_t>(20));
  EXPECT_EQ(allocator.GetRequestedBytes(), static_cast<size_t>(10));
  EXPECT_EQ(allocator.GetAllocatedCount(), static_cast<size_t>(1));
}

TEST(RecordingSingleArenaBufferAllocatorTest,
     TestDoesNotRecordFailedTailAllocations) {
  constexpr size_t arena_size = 1024;
  uint8_t arena[arena_size];
  anet_runtime::RecordingSingleArenaBufferAllocator allocator(arena, arena_size);

  uint8_t* result =
      allocator.AllocatePersistentBuffer(/*size=*/2048, /*alignment=*/1);
  EXPECT_EQ(result, nullptr);
  EXPECT_EQ(allocator.GetUsedBytes(), static_cast<size_t>(0));
  EXPECT_EQ(allocator.GetRequestedBytes(), static_cast<size_t>(0));
  EXPECT_EQ(allocator.GetAllocatedCount(), static_cast<size_t>(0));
}

TEST(RecordingSingleArenaBufferAllocatorTest, TestRecordsHeadSizeAdjustment) {
  constexpr size_t arena_size = 1024;
  uint8_t arena[arena_size];
  anet_runtime::RecordingSingleArenaBufferAllocator allocator(arena, arena_size);

  uint8_t* resizable_buf = allocator.AllocateResizableBuffer(0, 1);
  EXPECT_NE(resizable_buf, nullptr);

  EXPECT_EQ(kAnetRuntimeOk,
            allocator.ResizeBuffer(resizable_buf, /*size=*/5, /*alignment=*/1));
  EXPECT_EQ(allocator.GetUsedBytes(), static_cast<size_t>(5));
  EXPECT_EQ(allocator.GetRequestedBytes(), static_cast<size_t>(5));
  // Head adjustments do not count as an allocation:
  EXPECT_EQ(allocator.GetAllocatedCount(), static_cast<size_t>(0));

  uint8_t* result =
      allocator.AllocatePersistentBuffer(/*size=*/15, /*alignment=*/1);
  EXPECT_NE(result, nullptr);
  EXPECT_EQ(allocator.GetUsedBytes(), static_cast<size_t>(20));
  EXPECT_EQ(allocator.GetRequestedBytes(), static_cast<size_t>(20));
  EXPECT_EQ(allocator.GetAllocatedCount(), static_cast<size_t>(1));
}

TEST(RecordingSingleArenaBufferAllocatorTest,
     TestRecordsMisalignedHeadSizeAdjustments) {
  constexpr size_t arena_size = 1024;
  uint8_t arena[arena_size];
  anet_runtime::RecordingSingleArenaBufferAllocator allocator(arena, arena_size);
  uint8_t* resizable_buf = allocator.AllocateResizableBuffer(0, 12);
  EXPECT_NE(resizable_buf, nullptr);

  EXPECT_EQ(kAnetRuntimeOk, allocator.ResizeBuffer(resizable_buf, /*size=*/10,
                                              /*alignment=*/12));
  // Validate used bytes in 8 byte range that can included alignment of 12:
  EXPECT_GE(allocator.GetUsedBytes(), static_cast<size_t>(10));
  EXPECT_LE(allocator.GetUsedBytes(), static_cast<size_t>(20));
  EXPECT_EQ(allocator.GetRequestedBytes(), static_cast<size_t>(10));
  // Head adjustments do not count as an allocation:
  EXPECT_EQ(allocator.GetAllocatedCount(), static_cast<size_t>(0));
}

TEST(RecordingSingleArenaBufferAllocatorTest,
     TestDoesNotRecordFailedTailAllocations2) {
  constexpr size_t arena_size = 1024;
  uint8_t arena[arena_size];
  anet_runtime::RecordingSingleArenaBufferAllocator allocator(arena, arena_size);

  uint8_t* resizable_buf = allocator.AllocateResizableBuffer(0, 1);
  EXPECT_NE(resizable_buf, nullptr);

  EXPECT_EQ(kAnetRuntimeError,
            allocator.ResizeBuffer(resizable_buf,
                                   /*size=*/2048, /*alignment=*/1));
  EXPECT_EQ(allocator.GetUsedBytes(), static_cast<size_t>(0));
  EXPECT_EQ(allocator.GetRequestedBytes(), static_cast<size_t>(0));
  EXPECT_EQ(allocator.GetAllocatedCount(), static_cast<size_t>(0));
}

ANET_RUNTIME_MICRO_TESTS_MAIN
