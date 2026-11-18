#include "anet_runtime/micro/arena_allocator/non_persistent_arena_buffer_allocator.h"

#include <cstdint>

#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

// Test the creation of the resizable buffer and exercise resize.
TEST(NonPersistentArenaBufferAllocatorTest, TestResizableBuffer) {
  constexpr size_t arena_size = 1024;
  uint8_t arena[arena_size];
  anet_runtime::NonPersistentArenaBufferAllocator allocator(arena, arena_size);

  uint8_t* resizable_buf = allocator.AllocateResizableBuffer(10, 1);
  EXPECT_EQ(resizable_buf, arena);

  EXPECT_EQ(kAnetRuntimeOk, allocator.ResizeBuffer(resizable_buf, /*size=*/100,
                                              /*alignment=*/1));
  EXPECT_EQ(static_cast<size_t>(100), allocator.GetNonPersistentUsedBytes());

  EXPECT_EQ(kAnetRuntimeOk, allocator.ResizeBuffer(resizable_buf, /*size=*/10,
                                              /*alignment=*/1));
  EXPECT_EQ(static_cast<size_t>(10), allocator.GetNonPersistentUsedBytes());

  EXPECT_EQ(
      allocator.ResizeBuffer(resizable_buf, /*size=*/1000, /*alignment=*/1),
      kAnetRuntimeOk);
  EXPECT_EQ(static_cast<size_t>(1000), allocator.GetNonPersistentUsedBytes());
}

// Test allocate and deallocate temp buffer.
TEST(NonPersistentArenaBufferAllocatorTest, TestTempBuffer) {
  constexpr size_t arena_size = 1024;
  uint8_t arena[arena_size];
  anet_runtime::NonPersistentArenaBufferAllocator allocator(arena, arena_size);

  constexpr size_t allocation_size = 100;
  uint8_t* temp = allocator.AllocateTemp(/*size=*/allocation_size,
                                         /*alignment=*/1);
  EXPECT_EQ(allocation_size, allocator.GetNonPersistentUsedBytes());

  EXPECT_EQ(allocator.GetAvailableMemory(/*alignment=*/1),
            arena_size - allocation_size);

  // Reset temp allocations and ensure GetAvailableMemory() is back to the
  // starting size:
  allocator.DeallocateTemp(temp);
  allocator.ResetTempAllocations();

  EXPECT_EQ(static_cast<size_t>(0), allocator.GetNonPersistentUsedBytes());
  EXPECT_EQ(allocator.GetAvailableMemory(/*alignment=*/1), arena_size);
}

// Resizable buffer cannot be allocated if there is still outstanding temp
// buffers.
TEST(NonPersistentArenaBufferAllocatorTest,
     TestAllocateResizeFailIfTempStillExists) {
  constexpr size_t arena_size = 1024;
  uint8_t arena[arena_size];
  anet_runtime::NonPersistentArenaBufferAllocator allocator(arena, arena_size);

  constexpr size_t allocation_size = 100;
  uint8_t* temp = allocator.AllocateTemp(/*size=*/allocation_size,
                                         /*alignment=*/1);
  // Deallocate does not free up temp buffer.
  allocator.DeallocateTemp(temp);

  EXPECT_EQ(allocator.AllocateResizableBuffer(allocation_size, 1), nullptr);
}

// Resizable buffer can be allocated if there are no  outstanding temp buffers.
TEST(NonPersistentArenaBufferAllocatorTest, TestAllocateResizePassIfNoTemp) {
  constexpr size_t arena_size = 1024;
  uint8_t arena[arena_size];
  anet_runtime::NonPersistentArenaBufferAllocator allocator(arena, arena_size);

  constexpr size_t allocation_size = 100;
  uint8_t* temp = allocator.AllocateTemp(/*size=*/allocation_size,
                                         /*alignment=*/1);
  // Deallocate does not free up temp buffer.
  allocator.DeallocateTemp(temp);
  EXPECT_EQ(allocator.ResetTempAllocations(), kAnetRuntimeOk);

  EXPECT_EQ(allocator.AllocateResizableBuffer(allocation_size, 1), arena);
}

// Cannot allocate more than one resizable buffer.
TEST(NonPersistentArenaBufferAllocatorTest,
     TestAllocateResizableFailIfResizableExists) {
  constexpr size_t arena_size = 1024;
  uint8_t arena[arena_size];
  anet_runtime::NonPersistentArenaBufferAllocator allocator(arena, arena_size);

  constexpr size_t allocation_size = 100;
  EXPECT_TRUE(allocator.AllocateResizableBuffer(/*size=*/allocation_size,
                                                /*alignment=*/1) != nullptr);

  EXPECT_TRUE(allocator.AllocateResizableBuffer(/*size=*/allocation_size,
                                                /*alignment=*/1) == nullptr);
}

// ResetTempAllocations() fail if there are still outstanding temp buffers
TEST(NonPersistentArenaBufferAllocatorTest,
     TestResetTempFailIfTempStillExists) {
  constexpr size_t arena_size = 1024;
  uint8_t arena[arena_size];
  anet_runtime::NonPersistentArenaBufferAllocator allocator(arena, arena_size);

  constexpr size_t allocation_size = 100;
  allocator.AllocateTemp(/*size=*/allocation_size,
                         /*alignment=*/1);

  EXPECT_EQ(allocator.ResetTempAllocations(), kAnetRuntimeError);
}

// Request more than allocated size for temp will fail
TEST(NonPersistentArenaBufferAllocatorTest,
     TestAllocateTempFailIfExceedAllowance) {
  constexpr size_t arena_size = 1024;
  uint8_t arena[arena_size];
  anet_runtime::NonPersistentArenaBufferAllocator allocator(arena, arena_size);

  EXPECT_TRUE(allocator.AllocateTemp(/*size=*/arena_size + 1,
                                     /*alignment=*/1) == nullptr);
}

// Request more than allocated size for resizable will fail
TEST(NonPersistentArenaBufferAllocatorTest,
     TestAllocateTempFailIfExceedAllowance2) {
  constexpr size_t arena_size = 1024;
  uint8_t arena[arena_size];
  anet_runtime::NonPersistentArenaBufferAllocator allocator(arena, arena_size);

  EXPECT_TRUE(allocator.AllocateResizableBuffer(
                  /*size=*/arena_size + 1, /*alignment=*/1) == nullptr);

  constexpr size_t allocation_size = 100;
  uint8_t* resizable_buffer =
      allocator.AllocateResizableBuffer(/*size=*/allocation_size,
                                        /*alignment=*/1);
  EXPECT_EQ(resizable_buffer, arena);

  EXPECT_EQ(allocator.ResizeBuffer(resizable_buffer, /*size=*/arena_size + 1,
                                   /*alignment=*/1),
            kAnetRuntimeError);
}

// GetNonPersistentUsedBytes() reports memory for both resizable buffer and temp
// buffers.
TEST(NonPersistentArenaBufferAllocatorTest, TestGetNonPersistentUsedBytes) {
  constexpr size_t arena_size = 1024;
  uint8_t arena[arena_size];
  anet_runtime::NonPersistentArenaBufferAllocator allocator(arena, arena_size);

  constexpr size_t allocation_size = 100;
  EXPECT_TRUE(arena ==
              allocator.AllocateResizableBuffer(/*size=*/allocation_size,
                                                /*alignment=*/1));

  EXPECT_TRUE(allocator.AllocateTemp(/*size=*/arena_size - allocation_size,
                                     /*alignment=*/1) != nullptr);

  EXPECT_EQ(allocator.GetNonPersistentUsedBytes(), arena_size);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
