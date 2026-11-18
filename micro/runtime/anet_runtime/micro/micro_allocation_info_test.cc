#include "anet_runtime/micro/micro_allocation_info.h"

#include "anet_runtime/micro/arena_allocator/single_arena_buffer_allocator.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

TEST(MicroAllocationInfoTest, TestSingleSubgraph) {
  constexpr int kArenaSize = 1024;
  uint8_t arena[kArenaSize];
  const anet_runtime::Model* model = anet_runtime::testing::GetSimpleMockModel();
  anet_runtime::SingleArenaBufferAllocator allocator(arena, kArenaSize);
  anet_runtime::AllocationInfoBuilder builder(model, &allocator);
  builder.CreateAllocationInfo(0);
  anet_runtime::MicroAllocator* micro_allocator =
      anet_runtime::MicroAllocator::Create(arena, kArenaSize);
  anet_runtime::SubgraphAllocations* subgraph_allocations =
      micro_allocator->StartModelAllocation(model);
  builder.InitializeAllocationInfo(nullptr, subgraph_allocations);
  builder.MarkAllocationLifetimes(0, nullptr, nullptr, subgraph_allocations);
  EXPECT_EQ(builder.AllocationCount(), 4);
  anet_runtime::AllocationInfo* allocation_info = builder.Finish();
  EXPECT_EQ(allocation_info[0].first_created, 0);
  EXPECT_EQ(allocation_info[0].last_used, 2);
  EXPECT_EQ(allocation_info[1].first_created, -1);
  EXPECT_EQ(allocation_info[1].last_used, 2);
  EXPECT_EQ(allocation_info[2].first_created, 1);
  EXPECT_EQ(allocation_info[2].last_used, 2);
  EXPECT_EQ(allocation_info[3].first_created, 2);
  EXPECT_EQ(allocation_info[3].last_used, 2);
}

TEST(MicroAllocationInfoTest, TestSingleSubgraphWithIntermediates) {
  constexpr int kArenaSize = 1024;
  uint8_t arena[kArenaSize];
  const anet_runtime::Model* model = anet_runtime::testing::GetSimpleStatefulModel();
  anet_runtime::SingleArenaBufferAllocator allocator(arena, kArenaSize);
  anet_runtime::AllocationInfoBuilder builder(model, &allocator);
  builder.CreateAllocationInfo(0);
  anet_runtime::MicroAllocator* micro_allocator =
      anet_runtime::MicroAllocator::Create(arena, kArenaSize);
  anet_runtime::SubgraphAllocations* subgraph_allocations =
      micro_allocator->StartModelAllocation(model);
  builder.InitializeAllocationInfo(nullptr, subgraph_allocations);
  builder.MarkAllocationLifetimes(0, nullptr, nullptr, subgraph_allocations);
  EXPECT_EQ(builder.AllocationCount(), 4);
  anet_runtime::AllocationInfo* allocation_info = builder.Finish();
  EXPECT_EQ(allocation_info[0].first_created, 0);
  EXPECT_EQ(allocation_info[0].last_used, 1);
  EXPECT_EQ(allocation_info[0].needs_allocating, true);
  EXPECT_EQ(allocation_info[1].first_created, 1);
  EXPECT_EQ(allocation_info[1].last_used, 1);
  EXPECT_EQ(allocation_info[1].needs_allocating, true);
  EXPECT_EQ(allocation_info[2].first_created, 1);
  EXPECT_EQ(allocation_info[2].last_used, 1);
  EXPECT_EQ(allocation_info[2].needs_allocating, true);
  EXPECT_EQ(allocation_info[3].first_created, -1);
  EXPECT_EQ(allocation_info[3].last_used, -1);
  EXPECT_EQ(allocation_info[3].needs_allocating, false);
}

TEST(MicroAllocationInfoTest, TestMultiSubgraphWithIf) {
  constexpr int kArenaSize = 1024;
  uint8_t arena[kArenaSize];
  const anet_runtime::Model* model =
      anet_runtime::testing::GetSimpleModelWithSubgraphsAndIf();
  anet_runtime::SingleArenaBufferAllocator allocator(arena, kArenaSize);
  anet_runtime::AllocationInfoBuilder builder(model, &allocator);
  builder.CreateAllocationInfo(0);
  anet_runtime::MicroAllocator* micro_allocator =
      anet_runtime::MicroAllocator::Create(arena, kArenaSize);
  anet_runtime::SubgraphAllocations* subgraph_allocations =
      micro_allocator->StartModelAllocation(model);
  builder.InitializeAllocationInfo(nullptr, subgraph_allocations);
  builder.MarkAllocationLifetimes(0, nullptr, nullptr, subgraph_allocations);
  EXPECT_EQ(builder.AllocationCount(), 10);
  anet_runtime::AllocationInfo* allocation_info = builder.Finish();
  EXPECT_EQ(allocation_info[0].first_created, 0);
  EXPECT_EQ(allocation_info[0].last_used, 5);
  EXPECT_EQ(allocation_info[1].first_created, 0);
  EXPECT_EQ(allocation_info[1].last_used, 5);
  EXPECT_EQ(allocation_info[2].first_created, 0);
  EXPECT_EQ(allocation_info[2].last_used, 5);
  EXPECT_EQ(allocation_info[3].first_created, 1);
  EXPECT_EQ(allocation_info[3].last_used, 5);
  EXPECT_EQ(allocation_info[4].first_created, 2);
  EXPECT_EQ(allocation_info[4].last_used, 3);
  EXPECT_EQ(allocation_info[5].first_created, 2);
  EXPECT_EQ(allocation_info[5].last_used, 3);
  EXPECT_EQ(allocation_info[6].first_created, 3);
  EXPECT_EQ(allocation_info[6].last_used, 3);
  EXPECT_EQ(allocation_info[7].first_created, 4);
  EXPECT_EQ(allocation_info[7].last_used, 5);
  EXPECT_EQ(allocation_info[8].first_created, 4);
  EXPECT_EQ(allocation_info[8].last_used, 5);
  EXPECT_EQ(allocation_info[9].first_created, 5);
  EXPECT_EQ(allocation_info[9].last_used, 5);
}

TEST(MicroAllocationInfoTest, TestMultiSubgraphWithIfAndEmptySubgraph) {
  constexpr int kArenaSize = 1024;
  uint8_t arena[kArenaSize];
  const anet_runtime::Model* model =
      anet_runtime::testing::GetSimpleModelWithIfAndEmptySubgraph();
  anet_runtime::SingleArenaBufferAllocator allocator(arena, kArenaSize);
  anet_runtime::AllocationInfoBuilder builder(model, &allocator);
  builder.CreateAllocationInfo(0);
  anet_runtime::MicroAllocator* micro_allocator =
      anet_runtime::MicroAllocator::Create(arena, kArenaSize);
  anet_runtime::SubgraphAllocations* subgraph_allocations =
      micro_allocator->StartModelAllocation(model);
  builder.InitializeAllocationInfo(nullptr, subgraph_allocations);
  builder.MarkAllocationLifetimes(0, nullptr, nullptr, subgraph_allocations);
  EXPECT_EQ(builder.AllocationCount(), 10);
  anet_runtime::AllocationInfo* allocation_info = builder.Finish();
  EXPECT_EQ(allocation_info[0].first_created, 0);
  EXPECT_EQ(allocation_info[0].last_used, 4);
  EXPECT_EQ(allocation_info[1].first_created, 0);
  EXPECT_EQ(allocation_info[1].last_used, 4);
  EXPECT_EQ(allocation_info[2].first_created, 0);
  EXPECT_EQ(allocation_info[2].last_used, 4);
  EXPECT_EQ(allocation_info[3].first_created, 1);
  EXPECT_EQ(allocation_info[3].last_used, 4);
  EXPECT_EQ(allocation_info[4].first_created, 2);
  EXPECT_EQ(allocation_info[4].last_used, 3);
  EXPECT_EQ(allocation_info[5].first_created, 2);
  EXPECT_EQ(allocation_info[5].last_used, 3);
  EXPECT_EQ(allocation_info[6].first_created, 3);
  EXPECT_EQ(allocation_info[6].last_used, 3);
  EXPECT_EQ(allocation_info[7].first_created, 4);
  EXPECT_EQ(allocation_info[7].last_used, 4);
  EXPECT_EQ(allocation_info[8].first_created, 4);
  EXPECT_EQ(allocation_info[8].last_used, 4);
  EXPECT_EQ(allocation_info[9].first_created, 4);
  EXPECT_EQ(allocation_info[9].last_used, 4);
}

TEST(MicroAllocationInfoTest, TestMultiSubgraphWithIfAndInputSubgraphOverlap) {
  constexpr int kArenaSize = 2048;
  uint8_t arena[kArenaSize];
  const anet_runtime::Model* model =
      anet_runtime::testing::GetModelWithIfAndSubgraphInputTensorOverlap();
  anet_runtime::SingleArenaBufferAllocator allocator(arena, kArenaSize);
  anet_runtime::AllocationInfoBuilder builder(model, &allocator);
  builder.CreateAllocationInfo(0);
  anet_runtime::MicroAllocator* micro_allocator =
      anet_runtime::MicroAllocator::Create(arena, kArenaSize);
  anet_runtime::SubgraphAllocations* subgraph_allocations =
      micro_allocator->StartModelAllocation(model);
  builder.InitializeAllocationInfo(nullptr, subgraph_allocations);
  builder.MarkAllocationLifetimes(0, nullptr, nullptr, subgraph_allocations);
  EXPECT_EQ(builder.AllocationCount(), 11);
  anet_runtime::AllocationInfo* allocation_info = builder.Finish();
  EXPECT_EQ(allocation_info[0].first_created, 0);
  EXPECT_EQ(allocation_info[0].last_used, 5);
  EXPECT_EQ(allocation_info[1].first_created, 0);
  EXPECT_EQ(allocation_info[1].last_used, 5);
  EXPECT_EQ(allocation_info[2].first_created, 0);
  EXPECT_EQ(allocation_info[2].last_used, 6);
  EXPECT_EQ(allocation_info[3].first_created, 1);
  EXPECT_EQ(allocation_info[3].last_used, 6);
  EXPECT_EQ(allocation_info[4].first_created, 6);
  EXPECT_EQ(allocation_info[4].last_used, 6);
  EXPECT_EQ(allocation_info[5].first_created, 2);
  EXPECT_EQ(allocation_info[5].last_used, 3);
  EXPECT_EQ(allocation_info[6].first_created, 2);
  EXPECT_EQ(allocation_info[6].last_used, 3);
  EXPECT_EQ(allocation_info[7].first_created, 3);
  EXPECT_EQ(allocation_info[7].last_used, 3);
  EXPECT_EQ(allocation_info[8].first_created, 4);
  EXPECT_EQ(allocation_info[8].last_used, 5);
  EXPECT_EQ(allocation_info[9].first_created, 4);
  EXPECT_EQ(allocation_info[9].last_used, 5);
  EXPECT_EQ(allocation_info[10].first_created, 5);
  EXPECT_EQ(allocation_info[10].last_used, 5);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
