#include "anet_runtime/micro/fake_micro_context.h"

#include <cstdint>

#include "anet_runtime/micro/arena_allocator/single_arena_buffer_allocator.h"
#include "anet_runtime/micro/micro_allocator.h"
#include "anet_runtime/micro/micro_arena_constants.h"
#include "anet_runtime/micro/mock_micro_graph.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace {
using ::anet_runtime::testing::CreateTensor;
using ::anet_runtime::testing::IntArrayFromInts;

anet_runtime::FakeMicroContext CreateFakeMicroContext(
    SingleArenaBufferAllocator* simple_memory_allocator,
    MicroGraph* micro_graph) {
  // Some targets do not support dynamic memory (i.e., no malloc or new), thus,
  // the test need to place non-transitent memories in static variables. This is
  // safe because tests are guarateed to run serially.
  // Below structures are trivially destructible.
  static AnetRuntimeTensor tensors[2];
  static int input_shape[] = {1, 3};
  static int input_data[] = {1, 2, 3};

  static int output_shape[] = {1, 3};
  static float output_data[3];

  tensors[0] = CreateTensor(input_data, IntArrayFromInts(input_shape));
  tensors[1] = CreateTensor(output_data, IntArrayFromInts(output_shape));

  anet_runtime::FakeMicroContext fake_micro_context(tensors, simple_memory_allocator,
                                              micro_graph);
  return fake_micro_context;
}

}  // namespace
}  // namespace anet_runtime

TEST(FakeMicroContextTest, TestGetBeforeRequestScratchBufferWouldReturnNull) {
  constexpr size_t kArenaSize = 1024;
  uint8_t arena_buffer[kArenaSize];
  anet_runtime::SingleArenaBufferAllocator simple_memory_allocator(arena_buffer,
                                                             kArenaSize);
  anet_runtime::MockMicroGraph dummy_micro_graph{&simple_memory_allocator};

  anet_runtime::FakeMicroContext micro_context = anet_runtime::CreateFakeMicroContext(
      &simple_memory_allocator, &dummy_micro_graph);

  EXPECT_EQ(micro_context.GetScratchBuffer(0), nullptr);
}

TEST(FakeMicroContextTest, TestRequestScratchBufferAndThenGetShouldSucceed) {
  constexpr size_t kArenaSize = 1024;
  uint8_t arena_buffer[kArenaSize];
  anet_runtime::SingleArenaBufferAllocator simple_memory_allocator(arena_buffer,
                                                             kArenaSize);
  anet_runtime::MockMicroGraph dummy_micro_graph{&simple_memory_allocator};

  anet_runtime::FakeMicroContext micro_context = anet_runtime::CreateFakeMicroContext(
      &simple_memory_allocator, &dummy_micro_graph);

  constexpr size_t kScratchBufferSize = 16;
  int scratch_buffer_index = -1;
  EXPECT_EQ(micro_context.RequestScratchBufferInArena(kScratchBufferSize,
                                                      &scratch_buffer_index),
            kAnetRuntimeOk);
  EXPECT_EQ(scratch_buffer_index, 0);
  EXPECT_NE(micro_context.GetScratchBuffer(scratch_buffer_index), nullptr);

  EXPECT_EQ(micro_context.RequestScratchBufferInArena(kScratchBufferSize,
                                                      &scratch_buffer_index),
            kAnetRuntimeOk);
  EXPECT_EQ(scratch_buffer_index, 1);
  EXPECT_NE(micro_context.GetScratchBuffer(scratch_buffer_index), nullptr);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
