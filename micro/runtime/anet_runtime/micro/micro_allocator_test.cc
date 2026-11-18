#include "anet_runtime/micro/micro_allocator.h"

#include <cstdint>

#include "anet_runtime/micro/arena_allocator/single_arena_buffer_allocator.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/memory_planner/greedy_memory_planner.h"
#include "anet_runtime/micro/memory_planner/non_persistent_buffer_planner_shim.h"
#include "anet_runtime/micro/micro_arena_constants.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"
#include "anet_runtime/micro/testing/test_conv_model.h"

namespace anet_runtime {
namespace testing {
namespace {

constexpr int t0 = 0;
constexpr int t1 = 1;
constexpr int t2 = 2;
constexpr int t3 = 3;
constexpr int t4 = 4;
constexpr int t5 = 5;

void VerifyMockAnetRuntimeTensor(AnetRuntimeTensor* tensor, bool is_variable = false) {
  EXPECT_EQ(kAnetRuntimeInt32, tensor->type);
  EXPECT_EQ(1, tensor->dims->size);
  EXPECT_EQ(1, tensor->dims->data[0]);
  EXPECT_EQ(is_variable, tensor->is_variable);
  EXPECT_EQ(static_cast<size_t>(4), tensor->bytes);
  EXPECT_NE(nullptr, tensor->data.raw);
  EXPECT_EQ(static_cast<size_t>(0),
            (reinterpret_cast<std::uintptr_t>(tensor->data.raw) %
             MicroArenaBufferAlignment()));
}

// TODO(b/203663932): remove the usage of uint8 weight, which is deprecated.
void VerifyMockWeightAnetRuntimeTensor(AnetRuntimeTensor* tensor) {
  EXPECT_EQ(kAnetRuntimeInt8, tensor->type);
  EXPECT_EQ(1, tensor->dims->size);
  EXPECT_EQ(1, tensor->dims->data[0]);
  EXPECT_EQ(static_cast<size_t>(1), tensor->bytes);
  EXPECT_NE(nullptr, tensor->data.raw);
}

void VerifyMockAnetRuntimeEvalTensor(AnetRuntimeEvalTensor* tensor) {
  EXPECT_EQ(kAnetRuntimeInt32, tensor->type);
  EXPECT_EQ(1, tensor->dims->size);
  EXPECT_EQ(1, tensor->dims->data[0]);
  size_t buffer_size;
  EXPECT_EQ(kAnetRuntimeOk,
            anet_runtime::AnetRuntimeEvalTensorByteLength(tensor, &buffer_size));
  EXPECT_EQ(static_cast<size_t>(4), buffer_size);
  EXPECT_NE(nullptr, tensor->data.raw);
  EXPECT_EQ(static_cast<size_t>(0),
            (reinterpret_cast<std::uintptr_t>(tensor->data.raw) %
             MicroArenaBufferAlignment()));
}

void VerifyMockWeightAnetRuntimeEvalTensor(AnetRuntimeEvalTensor* tensor) {
  EXPECT_EQ(kAnetRuntimeInt8, tensor->type);
  EXPECT_EQ(1, tensor->dims->size);
  EXPECT_EQ(1, tensor->dims->data[0]);
  size_t buffer_size;
  EXPECT_EQ(kAnetRuntimeOk,
            anet_runtime::AnetRuntimeEvalTensorByteLength(tensor, &buffer_size));
  EXPECT_EQ(static_cast<size_t>(1), buffer_size);
  EXPECT_NE(nullptr, tensor->data.raw);
}

// TODO(b/203664378): rename to reflect the function does more than just verify.
void AllocateAndVerifyMockTensor(const Model* model, MicroAllocator* allocator,
                                 SubgraphAllocations* subgraph_allocations,
                                 int tensor_idx, bool is_variable = false) {
  for (size_t subgraph_idx = 0; subgraph_idx < model->subgraphs()->size();
       subgraph_idx++) {
    VerifyMockAnetRuntimeTensor(
        allocator->AllocatePersistentAnetRuntimeTensor(model, subgraph_allocations,
                                                  tensor_idx, subgraph_idx),
        is_variable);
    VerifyMockAnetRuntimeEvalTensor(
        &subgraph_allocations[subgraph_idx].tensors[tensor_idx]);
  }
}

void AllocateAndVerifyMockWeightTensor(
    const Model* model, MicroAllocator* allocator,
    SubgraphAllocations* subgraph_allocations, int tensor_idx) {
  for (size_t subgraph_idx = 0; subgraph_idx < model->subgraphs()->size();
       subgraph_idx++) {
    VerifyMockWeightAnetRuntimeTensor(allocator->AllocatePersistentAnetRuntimeTensor(
        model, subgraph_allocations, tensor_idx, subgraph_idx));
    VerifyMockWeightAnetRuntimeEvalTensor(
        &subgraph_allocations[subgraph_idx].tensors[tensor_idx]);
  }
}

void EnsureUniqueVariableTensorBuffer(const Model* model,
                                      AnetRuntimeEvalTensor* eval_tensors,
                                      const int variable_tensor_idx) {
  for (size_t i = 0; i < GetModelTensorCount(model); i++) {
    if (i != static_cast<size_t>(variable_tensor_idx)) {
      EXPECT_NE(eval_tensors[variable_tensor_idx].data.raw,
                eval_tensors[i].data.raw);
    }
  }
}

void VerifyRegistrationAndNodeAllocation(
    SubgraphAllocations* subgraph_allocations, size_t count,
    int num_subgraphs) {
  for (int subgraph_idx = 0; subgraph_idx < num_subgraphs; subgraph_idx++) {
    for (size_t i = 0; i < count; i++) {
      EXPECT_NE(&subgraph_allocations[subgraph_idx]
                     .node_and_registrations[i]
                     .registration,
                nullptr);
    }
  }
}

size_t GetArenaUsedBytesBySimpleMockModel(bool is_memory_planner_injected) {
  const int tensor_count = 4;
  const int node_count = 2;
  size_t eval_tensor_size = AlignSizeUp<AnetRuntimeEvalTensor>(tensor_count);
  size_t node_registration_size = AlignSizeUp<NodeAndRegistration>(node_count);

  const int activation_tensor_count = 3;
  size_t activation_tensor_buffer =
      activation_tensor_count * AlignSizeUp(1, MicroArenaBufferAlignment());

  size_t default_tail_usage =
      MicroAllocator::GetDefaultTailUsage(/*is_memory_plan_given=*/false);
  if (is_memory_planner_injected) {
    default_tail_usage =
        MicroAllocator::GetDefaultTailUsage(/*is_memory_plan_given=*/true);
  }

  return default_tail_usage + eval_tensor_size + node_registration_size +
         activation_tensor_buffer;
}

}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(MicroAllocatorTest, TestInitializeRuntimeTensor) {
  constexpr size_t arena_size = 1024;
  uint8_t arena[arena_size];
  anet_runtime::SingleArenaBufferAllocator* simple_allocator =
      anet_runtime::SingleArenaBufferAllocator::Create(arena, arena_size);

  const anet_runtime::Tensor* tensor = anet_runtime::testing::Create1dFlatbufferTensor(100);
  const flatbuffers::Vector<flatbuffers::Offset<anet_runtime::Buffer>>* buffers =
      anet_runtime::testing::CreateFlatbufferBuffers();

  AnetRuntimeTensor allocated_tensor;
  EXPECT_EQ(kAnetRuntimeOk,
            anet_runtime::internal::InitializeAnetRuntimeTensorFromFlatbuffer(
                simple_allocator, simple_allocator, /*allocate_temp=*/false,
                *tensor, buffers, &allocated_tensor));
  EXPECT_EQ(kAnetRuntimeInt32, allocated_tensor.type);
  EXPECT_EQ(1, allocated_tensor.dims->size);
  EXPECT_EQ(100, allocated_tensor.dims->data[0]);
  EXPECT_EQ(static_cast<size_t>(400), allocated_tensor.bytes);
  EXPECT_EQ(nullptr, allocated_tensor.data.i32);
  EXPECT_EQ(kAnetRuntimeArenaRw, allocated_tensor.allocation_type);

  simple_allocator->~SingleArenaBufferAllocator();
}

// TODO(b/162311891): Drop this test when InitializeAnetRuntimeTensorFromFlatbuffer()
// always allocates from temp (interpreter returns buffers from
// AnetRuntimeEvalTensor):
TEST(MicroAllocatorTest, TestInitializeTempRuntimeTensor) {
  constexpr size_t arena_size = 1024;
  uint8_t arena[arena_size];
  anet_runtime::SingleArenaBufferAllocator* simple_allocator =
      anet_runtime::SingleArenaBufferAllocator::Create(arena, arena_size);

  const anet_runtime::Tensor* tensor = anet_runtime::testing::Create1dFlatbufferTensor(100);
  const flatbuffers::Vector<flatbuffers::Offset<anet_runtime::Buffer>>* buffers =
      anet_runtime::testing::CreateFlatbufferBuffers();

  AnetRuntimeTensor allocated_temp_tensor;
  EXPECT_EQ(kAnetRuntimeOk,
            anet_runtime::internal::InitializeAnetRuntimeTensorFromFlatbuffer(
                simple_allocator, simple_allocator, /*allocate_temp=*/true,
                *tensor, buffers, &allocated_temp_tensor));
  EXPECT_EQ(kAnetRuntimeInt32, allocated_temp_tensor.type);
  EXPECT_EQ(1, allocated_temp_tensor.dims->size);
  EXPECT_EQ(100, allocated_temp_tensor.dims->data[0]);
  EXPECT_EQ(static_cast<size_t>(400), allocated_temp_tensor.bytes);
  EXPECT_EQ(nullptr, allocated_temp_tensor.data.i32);
  EXPECT_EQ(kAnetRuntimeArenaRw, allocated_temp_tensor.allocation_type);

  simple_allocator->~SingleArenaBufferAllocator();
}

TEST(MicroAllocatorTest, TestInitializeQuantizedTensor) {
  constexpr size_t arena_size = 1024;
  uint8_t arena[arena_size];
  anet_runtime::SingleArenaBufferAllocator* simple_allocator =
      anet_runtime::SingleArenaBufferAllocator::Create(arena, arena_size);

  const anet_runtime::Tensor* tensor =
      anet_runtime::testing::CreateQuantizedFlatbufferTensor(100);
  const flatbuffers::Vector<flatbuffers::Offset<anet_runtime::Buffer>>* buffers =
      anet_runtime::testing::CreateFlatbufferBuffers();

  AnetRuntimeTensor allocated_tensor;
  EXPECT_EQ(kAnetRuntimeOk,
            anet_runtime::internal::InitializeAnetRuntimeTensorFromFlatbuffer(
                simple_allocator, simple_allocator, /*allocate_temp=*/false,
                *tensor, buffers, &allocated_tensor));
  EXPECT_EQ(kAnetRuntimeInt32, allocated_tensor.type);
  EXPECT_EQ(1, allocated_tensor.dims->size);
  EXPECT_EQ(100, allocated_tensor.dims->data[0]);
  EXPECT_EQ(static_cast<size_t>(400), allocated_tensor.bytes);
  EXPECT_EQ(nullptr, allocated_tensor.data.i32);
  EXPECT_EQ(kAnetRuntimeArenaRw, allocated_tensor.allocation_type);

  simple_allocator->~SingleArenaBufferAllocator();
}

TEST(MicroAllocatorTest, TestMissingQuantization) {
  constexpr size_t arena_size = 1024;
  uint8_t arena[arena_size];
  anet_runtime::SingleArenaBufferAllocator* simple_allocator =
      anet_runtime::SingleArenaBufferAllocator::Create(arena, arena_size);

  const anet_runtime::Tensor* tensor =
      anet_runtime::testing::CreateMissingQuantizationFlatbufferTensor(100);
  const flatbuffers::Vector<flatbuffers::Offset<anet_runtime::Buffer>>* buffers =
      anet_runtime::testing::CreateFlatbufferBuffers();

  AnetRuntimeTensor allocated_tensor;
  EXPECT_EQ(kAnetRuntimeOk,
            anet_runtime::internal::InitializeAnetRuntimeTensorFromFlatbuffer(
                simple_allocator, simple_allocator, /*allocate_temp=*/false,
                *tensor, buffers, &allocated_tensor));
  EXPECT_EQ(kAnetRuntimeInt32, allocated_tensor.type);
  EXPECT_EQ(1, allocated_tensor.dims->size);
  EXPECT_EQ(100, allocated_tensor.dims->data[0]);
  EXPECT_EQ(static_cast<size_t>(400), allocated_tensor.bytes);
  EXPECT_EQ(nullptr, allocated_tensor.data.i32);
}

TEST(MicroAllocatorTest, TestFailsWhenModelStartsTwice) {
  const anet_runtime::Model* model = anet_runtime::testing::GetSimpleMockModel();
  anet_runtime::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::testing::GetTestingOpResolver(op_resolver));
  constexpr size_t arena_size = 1024;
  uint8_t arena[arena_size];
  anet_runtime::MicroAllocator* allocator =
      anet_runtime::MicroAllocator::Create(arena, arena_size);
  EXPECT_NE(nullptr, allocator);
  EXPECT_NE(nullptr, allocator->StartModelAllocation(model));
  EXPECT_EQ(nullptr, allocator->StartModelAllocation(model));
}

TEST(MicroAllocatorTest, TestFailsWithWrongSequence) {
  const anet_runtime::Model* model = anet_runtime::testing::GetSimpleMockModel();
  anet_runtime::ScratchBufferHandle* scratch_buffer_handles = nullptr;
  anet_runtime::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::testing::GetTestingOpResolver(op_resolver));
  anet_runtime::SubgraphAllocations* subgraph_allocations = nullptr;
  constexpr size_t arena_size = 1024;
  uint8_t arena[arena_size];
  anet_runtime::MicroAllocator* allocator =
      anet_runtime::MicroAllocator::Create(arena, arena_size);
  EXPECT_NE(nullptr, allocator);

  // We can't finish allocation before it ever got started.
  EXPECT_EQ(kAnetRuntimeError,
            allocator->FinishModelAllocation(model, subgraph_allocations,
                                             &scratch_buffer_handles));

  // Start twice is not allowed.
  EXPECT_NE(nullptr, allocator->StartModelAllocation(model));
  EXPECT_EQ(nullptr, allocator->StartModelAllocation(model));
}

TEST(MicroAllocatorTest, TestMockModelAllocation) {
  const anet_runtime::Model* model = anet_runtime::testing::GetSimpleMockModel();
  anet_runtime::ScratchBufferHandle* scratch_buffer_handles = nullptr;
  anet_runtime::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::testing::GetTestingOpResolver(op_resolver));
  constexpr size_t arena_size = 1024 + 16;
  uint8_t arena[arena_size];
  anet_runtime::MicroAllocator* allocator =
      anet_runtime::MicroAllocator::Create(arena, arena_size);
  EXPECT_NE(nullptr, allocator);
  anet_runtime::SubgraphAllocations* subgraph_allocations =
      allocator->StartModelAllocation(model);
  EXPECT_NE(nullptr, subgraph_allocations);
  EXPECT_EQ(kAnetRuntimeOk,
            allocator->FinishModelAllocation(model, subgraph_allocations,
                                             &scratch_buffer_handles));
  size_t expected_arena_used_bytes =
      anet_runtime::testing::GetArenaUsedBytesBySimpleMockModel(
          /*is_memory_planner_injected=*/false);
  EXPECT_EQ(allocator->used_bytes(), expected_arena_used_bytes);

  size_t model_tensor_size = anet_runtime::testing::GetModelTensorCount(model);
  EXPECT_EQ(static_cast<size_t>(4), model_tensor_size);

  anet_runtime::testing::AllocateAndVerifyMockTensor(model, allocator,
                                               subgraph_allocations, 0);
  anet_runtime::testing::AllocateAndVerifyMockWeightTensor(model, allocator,
                                                     subgraph_allocations, 1);
  anet_runtime::testing::AllocateAndVerifyMockTensor(model, allocator,
                                               subgraph_allocations, 2);
  anet_runtime::testing::AllocateAndVerifyMockTensor(model, allocator,
                                               subgraph_allocations, 3);

  AnetRuntimeEvalTensor* eval_tensors = subgraph_allocations[0].tensors;
  EXPECT_NE(eval_tensors[1].data.raw, eval_tensors[0].data.raw);
  EXPECT_NE(eval_tensors[2].data.raw, eval_tensors[0].data.raw);
  EXPECT_NE(eval_tensors[1].data.raw, eval_tensors[2].data.raw);
  EXPECT_NE(eval_tensors[3].data.raw, eval_tensors[0].data.raw);
  EXPECT_NE(eval_tensors[3].data.raw, eval_tensors[1].data.raw);
  EXPECT_NE(eval_tensors[3].data.raw, eval_tensors[2].data.raw);

  // SimpleMockModel has 2 operators:
  anet_runtime::testing::VerifyRegistrationAndNodeAllocation(subgraph_allocations,
                                                       /*count=*/2,
                                                       /*num_subgraphs=*/1);
}

TEST(MicroAllocatorTest, TestMockModelAllocationInTwoSeparateArenas) {
  const anet_runtime::Model* model = anet_runtime::testing::GetSimpleMockModel();
  anet_runtime::ScratchBufferHandle* scratch_buffer_handles = nullptr;
  anet_runtime::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::testing::GetTestingOpResolver(op_resolver));
  constexpr size_t arena_size = 1024;
  uint8_t persistent_arena[arena_size];
  uint8_t non_persistent_arena[arena_size];

  anet_runtime::MicroAllocator* allocator = anet_runtime::MicroAllocator::Create(
      persistent_arena, arena_size, non_persistent_arena, arena_size);
  EXPECT_NE(nullptr, allocator);
  anet_runtime::SubgraphAllocations* subgraph_allocations =
      allocator->StartModelAllocation(model);
  EXPECT_NE(nullptr, subgraph_allocations);
  EXPECT_EQ(kAnetRuntimeOk,
            allocator->FinishModelAllocation(model, subgraph_allocations,
                                             &scratch_buffer_handles));

  size_t model_tensor_size = anet_runtime::testing::GetModelTensorCount(model);
  EXPECT_EQ(static_cast<size_t>(4), model_tensor_size);

  anet_runtime::testing::AllocateAndVerifyMockTensor(model, allocator,
                                               subgraph_allocations, 0);
  anet_runtime::testing::AllocateAndVerifyMockWeightTensor(model, allocator,
                                                     subgraph_allocations, 1);
  anet_runtime::testing::AllocateAndVerifyMockTensor(model, allocator,
                                               subgraph_allocations, 2);
  anet_runtime::testing::AllocateAndVerifyMockTensor(model, allocator,
                                               subgraph_allocations, 3);

  AnetRuntimeEvalTensor* eval_tensors = subgraph_allocations[0].tensors;
  EXPECT_NE(eval_tensors[1].data.raw, eval_tensors[0].data.raw);
  EXPECT_NE(eval_tensors[2].data.raw, eval_tensors[0].data.raw);
  EXPECT_NE(eval_tensors[1].data.raw, eval_tensors[2].data.raw);
  EXPECT_NE(eval_tensors[3].data.raw, eval_tensors[0].data.raw);
  EXPECT_NE(eval_tensors[3].data.raw, eval_tensors[1].data.raw);
  EXPECT_NE(eval_tensors[3].data.raw, eval_tensors[2].data.raw);

  // SimpleMockModel has 2 operators:
  anet_runtime::testing::VerifyRegistrationAndNodeAllocation(subgraph_allocations,
                                                       /*count=*/2,
                                                       /*num_subgraphs=*/1);
}

TEST(MicroAllocatorTest, TestMockModelAllocationWithGivenMemoryPlanner) {
  const anet_runtime::Model* model = anet_runtime::testing::GetSimpleMockModel();
  anet_runtime::ScratchBufferHandle* scratch_buffer_handles = nullptr;
  anet_runtime::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::testing::GetTestingOpResolver(op_resolver));
  constexpr size_t arena_size = 1024;
  uint8_t arena[arena_size];
  anet_runtime::GreedyMemoryPlanner memory_planner;
  anet_runtime::MicroAllocator* allocator =
      anet_runtime::MicroAllocator::Create(arena, arena_size, &memory_planner);
  EXPECT_NE(nullptr, allocator);
  anet_runtime::SubgraphAllocations* subgraph_allocations =
      allocator->StartModelAllocation(model);
  EXPECT_NE(nullptr, subgraph_allocations);
  EXPECT_EQ(kAnetRuntimeOk,
            allocator->FinishModelAllocation(model, subgraph_allocations,
                                             &scratch_buffer_handles));
  size_t expected_arena_used_bytes =
      anet_runtime::testing::GetArenaUsedBytesBySimpleMockModel(
          /*is_memory_planner_injected=*/true);
  EXPECT_EQ(allocator->used_bytes(), expected_arena_used_bytes);

  size_t model_tensor_size = anet_runtime::testing::GetModelTensorCount(model);
  EXPECT_EQ(static_cast<size_t>(4), model_tensor_size);

  anet_runtime::testing::AllocateAndVerifyMockTensor(model, allocator,
                                               subgraph_allocations, 0);
  anet_runtime::testing::AllocateAndVerifyMockWeightTensor(model, allocator,
                                                     subgraph_allocations, 1);
  anet_runtime::testing::AllocateAndVerifyMockTensor(model, allocator,
                                               subgraph_allocations, 2);
  anet_runtime::testing::AllocateAndVerifyMockTensor(model, allocator,
                                               subgraph_allocations, 3);

  AnetRuntimeEvalTensor* eval_tensors = subgraph_allocations[0].tensors;
  EXPECT_NE(eval_tensors[1].data.raw, eval_tensors[0].data.raw);
  EXPECT_NE(eval_tensors[2].data.raw, eval_tensors[0].data.raw);
  EXPECT_NE(eval_tensors[1].data.raw, eval_tensors[2].data.raw);
  EXPECT_NE(eval_tensors[3].data.raw, eval_tensors[0].data.raw);
  EXPECT_NE(eval_tensors[3].data.raw, eval_tensors[1].data.raw);
  EXPECT_NE(eval_tensors[3].data.raw, eval_tensors[2].data.raw);

  // SimpleMockModel has 2 operators:
  anet_runtime::testing::VerifyRegistrationAndNodeAllocation(subgraph_allocations,
                                                       /*count=*/2,
                                                       /*num_subgraphs=*/1);
}

TEST(MicroAllocatorTest, TestMultiTenantAllocation) {
  // The `OpResolver` is shared among different models in this test for
  // simplicity but in practice you could have different `OpResolver`.
  anet_runtime::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::testing::GetTestingOpResolver(op_resolver));

  // Create a shared allocator.
  constexpr size_t arena_size = 4096;
  uint8_t arena[arena_size];
  anet_runtime::MicroAllocator* allocator =
      anet_runtime::MicroAllocator::Create(arena, arena_size);
  EXPECT_NE(nullptr, allocator);

  anet_runtime::ScratchBufferHandle* scratch_buffer_handles = nullptr;

  // Allocate for model 1. We use ComplexMockModel here to cover the code path
  // allocatig variables.
  const anet_runtime::Model* model1 = anet_runtime::testing::GetComplexMockModel();
  anet_runtime::SubgraphAllocations* subgraph_allocations1 =
      allocator->StartModelAllocation(model1);
  EXPECT_NE(nullptr, subgraph_allocations1);
  EXPECT_EQ(kAnetRuntimeOk,
            allocator->FinishModelAllocation(model1, subgraph_allocations1,
                                             &scratch_buffer_handles));
  const size_t single_model_used_bytes = allocator->used_bytes();

  // Allocate for model 2.
  const anet_runtime::Model* model2 = anet_runtime::testing::GetComplexMockModel();
  anet_runtime::SubgraphAllocations* subgraph_allocations2 =
      allocator->StartModelAllocation(model2);
  EXPECT_NE(nullptr, subgraph_allocations2);
  EXPECT_EQ(kAnetRuntimeOk,
            allocator->FinishModelAllocation(model2, subgraph_allocations2,
                                             &scratch_buffer_handles));

  // Allocation for two instances of the same model takes less memory as `head`
  // of the arena is reused.
  EXPECT_LE(allocator->used_bytes(), 2 * single_model_used_bytes);
}

TEST(MicroAllocatorTest, TestMultiTenantAllocationInTwoSeparateArenas) {
  // The `OpResolver` is shared among different models in this test for
  // simplicity but in practice you could have different `OpResolver`.
  anet_runtime::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::testing::GetTestingOpResolver(op_resolver));

  // Create a shared allocator.
  constexpr size_t arena_size = 4096;
  uint8_t persistent_arena[arena_size];
  uint8_t non_persistent_arena[arena_size];

  anet_runtime::MicroAllocator* allocator = anet_runtime::MicroAllocator::Create(
      persistent_arena, arena_size, non_persistent_arena, arena_size);
  EXPECT_NE(nullptr, allocator);
  anet_runtime::ScratchBufferHandle* scratch_buffer_handles = nullptr;

  // Allocate for model 1. We use ComplexMockModel here to cover the code path
  // allocatig variables.
  const anet_runtime::Model* model1 = anet_runtime::testing::GetComplexMockModel();
  anet_runtime::SubgraphAllocations* subgraph_allocations1 =
      allocator->StartModelAllocation(model1);
  EXPECT_NE(nullptr, subgraph_allocations1);
  EXPECT_EQ(kAnetRuntimeOk,
            allocator->FinishModelAllocation(model1, subgraph_allocations1,
                                             &scratch_buffer_handles));
  const size_t single_model_used_bytes = allocator->used_bytes();

  // Allocate for model 2.
  const anet_runtime::Model* model2 = anet_runtime::testing::GetComplexMockModel();
  anet_runtime::SubgraphAllocations* subgraph_allocations2 =
      allocator->StartModelAllocation(model2);
  EXPECT_NE(nullptr, subgraph_allocations2);
  EXPECT_EQ(kAnetRuntimeOk,
            allocator->FinishModelAllocation(model2, subgraph_allocations2,
                                             &scratch_buffer_handles));

  // Allocation for two instances of the same model takes less memory as `head`
  // of the arena is reused.
  EXPECT_LE(allocator->used_bytes(), 2 * single_model_used_bytes);
}

TEST(MicroAllocatorTest, TestAllocationForModelsWithBranches) {
  const anet_runtime::Model* model = anet_runtime::testing::GetSimpleModelWithBranch();
  anet_runtime::ScratchBufferHandle* scratch_buffer_handles = nullptr;
  anet_runtime::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::testing::GetTestingOpResolver(op_resolver));
  constexpr size_t arena_size = 4096;
  uint8_t arena[arena_size];
  anet_runtime::MicroAllocator* allocator =
      anet_runtime::MicroAllocator::Create(arena, arena_size);
  EXPECT_NE(nullptr, allocator);
  anet_runtime::SubgraphAllocations* subgraph_allocations =
      allocator->StartModelAllocation(model);
  EXPECT_NE(nullptr, subgraph_allocations);
  EXPECT_EQ(kAnetRuntimeOk,
            allocator->FinishModelAllocation(model, subgraph_allocations,
                                             &scratch_buffer_handles));

  int8_t* start =
      anet_runtime::micro::GetTensorData<int8_t>(&subgraph_allocations[0].tensors[0]);
  // Check test_helpers.cc BuildSimpleModelWithBranch for model structure.
  // t0 is the first tensor, so place it in offset 0.
  EXPECT_EQ(0, anet_runtime::micro::GetTensorData<int8_t>(
                   &subgraph_allocations[0].tensors[0]) -
                   start);
  // bytes = 2 * 2 * 3 * sizeof(float32) = 48, same for other tensors.
  size_t buffer_size;
  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::AnetRuntimeEvalTensorByteLength(
                           &subgraph_allocations[0].tensors[0], &buffer_size));
  EXPECT_EQ(static_cast<size_t>(48), buffer_size);
  // t1 can't reuse any memory, as n0 requires both t0 and t1.
  EXPECT_EQ(96, anet_runtime::micro::GetTensorData<int8_t>(
                    &subgraph_allocations[0].tensors[1]) -
                    start);
  // t2 can't reuse any memory, as n1 requires both t0 and t2. Also n2 requires
  // both t1 and t2.
  EXPECT_EQ(48, anet_runtime::micro::GetTensorData<int8_t>(
                    &subgraph_allocations[0].tensors[2]) -
                    start);
  // t3 reuses the same memory from t0 as t0 is not an input to any node.
  EXPECT_EQ(0, anet_runtime::micro::GetTensorData<int8_t>(
                   &subgraph_allocations[0].tensors[3]) -
                   start);

  // SimpleModelWithBranch has 3 operators:
  anet_runtime::testing::VerifyRegistrationAndNodeAllocation(subgraph_allocations,
                                                       /*count=*/3,
                                                       /*num_subgraphs=*/1);
}

TEST(MicroAllocatorTest, TestAllocationForComplexModelAllocation) {
  const anet_runtime::Model* model = anet_runtime::testing::GetComplexMockModel();
  anet_runtime::ScratchBufferHandle* scratch_buffer_handles = nullptr;
  anet_runtime::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::testing::GetTestingOpResolver(op_resolver));
  constexpr size_t arena_size = 2048;
  uint8_t arena[arena_size];
  anet_runtime::MicroAllocator* allocator =
      anet_runtime::MicroAllocator::Create(arena, arena_size);
  EXPECT_NE(nullptr, allocator);
  anet_runtime::SubgraphAllocations* subgraph_allocations =
      allocator->StartModelAllocation(model);
  EXPECT_NE(nullptr, subgraph_allocations);
  EXPECT_EQ(kAnetRuntimeOk,
            allocator->FinishModelAllocation(model, subgraph_allocations,
                                             &scratch_buffer_handles));

  size_t model_tensor_size = anet_runtime::testing::GetModelTensorCount(model);
  EXPECT_EQ(static_cast<size_t>(10), model_tensor_size);

  // NOTE: Tensor indexes match the values in GetComplexMockModel().
  anet_runtime::testing::AllocateAndVerifyMockTensor(model, allocator,
                                               subgraph_allocations, 0);
  anet_runtime::testing::AllocateAndVerifyMockTensor(model, allocator,
                                               subgraph_allocations, 1,
                                               /*is_variable=*/
                                               true);
  anet_runtime::testing::AllocateAndVerifyMockWeightTensor(model, allocator,
                                                     subgraph_allocations, 2);
  anet_runtime::testing::AllocateAndVerifyMockTensor(model, allocator,
                                               subgraph_allocations, 3);
  anet_runtime::testing::AllocateAndVerifyMockTensor(model, allocator,
                                               subgraph_allocations, 4,
                                               /*is_variable=*/
                                               true);
  anet_runtime::testing::AllocateAndVerifyMockWeightTensor(model, allocator,
                                                     subgraph_allocations, 5);
  anet_runtime::testing::AllocateAndVerifyMockTensor(model, allocator,
                                               subgraph_allocations, 6);
  anet_runtime::testing::AllocateAndVerifyMockTensor(model, allocator,
                                               subgraph_allocations, 7,
                                               /*is_variable=*/
                                               true);
  anet_runtime::testing::AllocateAndVerifyMockWeightTensor(model, allocator,
                                                     subgraph_allocations, 8);
  anet_runtime::testing::AllocateAndVerifyMockTensor(model, allocator,
                                               subgraph_allocations, 9);

  // // Ensure that variable tensors have unique address
  anet_runtime::testing::EnsureUniqueVariableTensorBuffer(
      model, subgraph_allocations[0].tensors, 1);
  anet_runtime::testing::EnsureUniqueVariableTensorBuffer(
      model, subgraph_allocations[0].tensors, 4);
  anet_runtime::testing::EnsureUniqueVariableTensorBuffer(
      model, subgraph_allocations[0].tensors, 7);

  // ComplexMockModel has 3 operators:
  anet_runtime::testing::VerifyRegistrationAndNodeAllocation(subgraph_allocations,
                                                       /*count=*/3,
                                                       /*num_subgraphs=*/1);
}

TEST(MicroAllocatorTest, OfflinePlannerBranchesAllOnline) {
  int version = 1;
  int subgraph = 0;
  constexpr int number_tensors = 4;
  anet_runtime::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::testing::GetTestingOpResolver(op_resolver));
  const int32_t metadata_buffer[anet_runtime::testing::kOfflinePlannerHeaderSize +
                                number_tensors] = {version, subgraph,
                                                   number_tensors,  // header
                                                   // memory offsets:
                                                   -1, -1, -1, -1};

  // The structure is identical to the one in
  // TestAllocationForModelsWithBranches
  int number_connections = 3;
  anet_runtime::testing::NodeConnection node_list[3] = {{
                                                      {0},  // input
                                                      {1}   // output
                                                  },
                                                  {
                                                      {0},  // input
                                                      {2}   // output
                                                  },
                                                  {
                                                      {1, 2},  // input1, input2
                                                      {3}      // output
                                                  }};

  const anet_runtime::Model* model = anet_runtime::testing::GetModelWithOfflinePlanning(
      number_tensors, metadata_buffer, node_list, number_connections);

  anet_runtime::ScratchBufferHandle* scratch_buffer_handles = nullptr;

  constexpr size_t arena_size = 4096;
  uint8_t arena[arena_size];
  anet_runtime::MicroAllocator* allocator =
      anet_runtime::MicroAllocator::Create(arena, arena_size);

  anet_runtime::SubgraphAllocations* subgraph_allocations =
      allocator->StartModelAllocation(model);
  EXPECT_NE(nullptr, subgraph_allocations);
  EXPECT_EQ(kAnetRuntimeOk,
            allocator->FinishModelAllocation(model, subgraph_allocations,
                                             &scratch_buffer_handles));

  // Since all of the tensors are online planned and the model structure is
  // identical to that in TestAllocationForModelsWithBranches,
  // the offsets be should identical to that test.
  int8_t* start =
      anet_runtime::micro::GetTensorData<int8_t>(&subgraph_allocations[0].tensors[0]);
  EXPECT_EQ(0, anet_runtime::micro::GetTensorData<int8_t>(
                   &subgraph_allocations[0].tensors[0]) -
                   start);

  size_t buffer_size;
  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::AnetRuntimeEvalTensorByteLength(
                           &subgraph_allocations[0].tensors[0], &buffer_size));
  EXPECT_EQ(static_cast<size_t>(48), buffer_size);
  EXPECT_EQ(96, anet_runtime::micro::GetTensorData<int8_t>(
                    &subgraph_allocations[0].tensors[1]) -
                    start);
  EXPECT_EQ(48, anet_runtime::micro::GetTensorData<int8_t>(
                    &subgraph_allocations[0].tensors[2]) -
                    start);
  EXPECT_EQ(0, anet_runtime::micro::GetTensorData<int8_t>(
                   &subgraph_allocations[0].tensors[3]) -
                   start);
}

TEST(MicroAllocatorTest, OfflinePlannerBasic) {
  constexpr int number_tensors = 4;
  anet_runtime::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::testing::GetTestingOpResolver(op_resolver));
  const int32_t metadata_buffer[anet_runtime::testing::kOfflinePlannerHeaderSize +
                                number_tensors] = {1,         0, number_tensors,
                                                   /*t0=*/0,
                                                   /*t1=*/48,
                                                   /*t2=*/0,
                                                   /*t3=*/48};
  constexpr int number_connections = 3;
  anet_runtime::testing::NodeConnection node_list[number_connections] = {
      {/*input=*/{anet_runtime::testing::t0},
       /*output=*/{anet_runtime::testing::t1}},
      {/*input=*/{anet_runtime::testing::t1},
       /*output=*/{anet_runtime::testing::t2}},
      {/*input=*/{anet_runtime::testing::t2},
       /*output=*/{anet_runtime::testing::t3}}};

  const anet_runtime::Model* model = anet_runtime::testing::GetModelWithOfflinePlanning(
      number_tensors, metadata_buffer, node_list, number_connections);

  anet_runtime::ScratchBufferHandle* scratch_buffer_handles = nullptr;
  constexpr size_t arena_size = 4096;
  uint8_t arena[arena_size];
  anet_runtime::MicroAllocator* allocator =
      anet_runtime::MicroAllocator::Create(arena, arena_size);

  anet_runtime::SubgraphAllocations* subgraph_allocations =
      allocator->StartModelAllocation(model);
  EXPECT_NE(nullptr, subgraph_allocations);
  EXPECT_EQ(kAnetRuntimeOk,
            allocator->FinishModelAllocation(model, subgraph_allocations,
                                             &scratch_buffer_handles));

  int8_t* start =
      anet_runtime::micro::GetTensorData<int8_t>(&subgraph_allocations[0].tensors[0]);
  EXPECT_EQ(0, anet_runtime::micro::GetTensorData<int8_t>(
                   &subgraph_allocations[0].tensors[0]) -
                   start);
  EXPECT_EQ(48, anet_runtime::micro::GetTensorData<int8_t>(
                    &subgraph_allocations[0].tensors[1]) -
                    start);
  EXPECT_EQ(0, anet_runtime::micro::GetTensorData<int8_t>(
                   &subgraph_allocations[0].tensors[2]) -
                   start);
  EXPECT_EQ(48, anet_runtime::micro::GetTensorData<int8_t>(
                    &subgraph_allocations[0].tensors[3]) -
                    start);
}

TEST(MicroAllocatorTest, OfflinePlannerOverlappingAllocation) {
  constexpr int number_tensors = 4;
  anet_runtime::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::testing::GetTestingOpResolver(op_resolver));
  const int32_t metadata_buffer[anet_runtime::testing::kOfflinePlannerHeaderSize +
                                number_tensors] = {/*version=*/1,
                                                   /*subgraph=*/0,
                                                   number_tensors,
                                                   /*t0=*/0,
                                                   /*t1=*/0,
                                                   /*t2=*/48,
                                                   /*t3=*/-1};

  int number_connections = 2;
  anet_runtime::testing::NodeConnection node_list[2] = {
      {/*input, scratch=*/{anet_runtime::testing::t0, anet_runtime::testing::t1},
       /*output=*/{anet_runtime::testing::t2}},
      {/*input=*/{anet_runtime::testing::t2},
       /*output=*/{anet_runtime::testing::t3}},
  };

  const anet_runtime::Model* model = anet_runtime::testing::GetModelWithOfflinePlanning(
      number_tensors, metadata_buffer, node_list, number_connections);

  anet_runtime::ScratchBufferHandle* scratch_buffer_handles = nullptr;
  constexpr size_t arena_size = 4096;
  uint8_t arena[arena_size];
  anet_runtime::MicroAllocator* allocator =
      anet_runtime::MicroAllocator::Create(arena, arena_size);

  anet_runtime::SubgraphAllocations* subgraph_allocations =
      allocator->StartModelAllocation(model);
  EXPECT_NE(nullptr, subgraph_allocations);
  EXPECT_EQ(kAnetRuntimeOk,
            allocator->FinishModelAllocation(model, subgraph_allocations,
                                             &scratch_buffer_handles));

  int8_t* start =
      anet_runtime::micro::GetTensorData<int8_t>(&subgraph_allocations[0].tensors[0]);
  EXPECT_EQ(0, anet_runtime::micro::GetTensorData<int8_t>(
                   &subgraph_allocations[0].tensors[0]) -
                   start);
  EXPECT_EQ(0, anet_runtime::micro::GetTensorData<int8_t>(
                   &subgraph_allocations[0].tensors[1]) -
                   start);
  EXPECT_EQ(48, anet_runtime::micro::GetTensorData<int8_t>(
                    &subgraph_allocations[0].tensors[2]) -
                    start);
  EXPECT_EQ(0, anet_runtime::micro::GetTensorData<int8_t>(
                   &subgraph_allocations[0].tensors[3]) -
                   start);
  // EXPECT_EQ(static_cast<size_t>(48), context.tensors[0].bytes);
}

TEST(MicroAllocatorTest, OfflinePlannerOfflineOnline) {
  constexpr int number_tensors = 5;
  anet_runtime::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::testing::GetTestingOpResolver(op_resolver));
  const int32_t metadata_buffer[anet_runtime::testing::kOfflinePlannerHeaderSize +
                                number_tensors] = {/*version=*/1,
                                                   /*subgraph=*/0,
                                                   number_tensors,
                                                   /*t0=*/0,
                                                   /*t1=*/48,
                                                   /*t2=*/-1,
                                                   /*t3=*/0,
                                                   /*t4=*/-1};

  constexpr int number_connections = 2;
  anet_runtime::testing::NodeConnection node_list[number_connections] = {
      {
          /*input, scratch=*/{anet_runtime::testing::t0, anet_runtime::testing::t1},
          /*output=*/{anet_runtime::testing::t2},
      },
      {
          /*input=*/{anet_runtime::testing::t2},
          /*output1, output2=*/{anet_runtime::testing::t3, anet_runtime::testing::t4},
      },
  };

  const anet_runtime::Model* model = anet_runtime::testing::GetModelWithOfflinePlanning(
      number_tensors, metadata_buffer, node_list, number_connections);

  anet_runtime::ScratchBufferHandle* scratch_buffer_handles = nullptr;
  constexpr size_t arena_size = 4096;
  uint8_t arena[arena_size];
  anet_runtime::MicroAllocator* allocator =
      anet_runtime::MicroAllocator::Create(arena, arena_size);

  anet_runtime::SubgraphAllocations* subgraph_allocations =
      allocator->StartModelAllocation(model);
  EXPECT_NE(nullptr, subgraph_allocations);
  EXPECT_EQ(kAnetRuntimeOk,
            allocator->FinishModelAllocation(model, subgraph_allocations,
                                             &scratch_buffer_handles));

  int8_t* start =
      anet_runtime::micro::GetTensorData<int8_t>(&subgraph_allocations[0].tensors[0]);
  EXPECT_EQ(0, anet_runtime::micro::GetTensorData<int8_t>(
                   &subgraph_allocations[0].tensors[0]) -
                   start);
  EXPECT_EQ(48, anet_runtime::micro::GetTensorData<int8_t>(
                    &subgraph_allocations[0].tensors[1]) -
                    start);
  EXPECT_EQ(96, anet_runtime::micro::GetTensorData<int8_t>(
                    &subgraph_allocations[0].tensors[2]) -
                    start);
  EXPECT_EQ(48, anet_runtime::micro::GetTensorData<int8_t>(
                    &subgraph_allocations[0].tensors[4]) -
                    start);
  EXPECT_EQ(0, anet_runtime::micro::GetTensorData<int8_t>(
                   &subgraph_allocations[0].tensors[3]) -
                   start);
}

TEST(MicroAllocatorTest, TestAllocatePersistentAnetRuntimeTensor) {
  const anet_runtime::Model* model = anet_runtime::GetModel(kTestConvModelData);
  constexpr size_t arena_size = 1024 * 12;
  uint8_t arena[arena_size];
  anet_runtime::MicroAllocator* allocator =
      anet_runtime::MicroAllocator::Create(arena, arena_size);
  EXPECT_NE(allocator, nullptr);

  AnetRuntimeTensor* tensor1 = allocator->AllocatePersistentAnetRuntimeTensor(
      model, /*subgraph_allocations=*/nullptr, /*tensor_index=*/1,
      /*subgraph_index=*/0);
  EXPECT_NE(tensor1, nullptr);
  EXPECT_NE(tensor1->quantization.params, nullptr);
  EXPECT_FALSE(tensor1->is_variable);

  AnetRuntimeTensor* tensor2 = allocator->AllocatePersistentAnetRuntimeTensor(
      model, /*subgraph_allocations=*/nullptr, /*tensor_index=*/2,
      /*subgraph_index=*/0);
  EXPECT_NE(tensor2, nullptr);
  EXPECT_NE(tensor2->quantization.params, nullptr);
  EXPECT_FALSE(tensor2->is_variable);

  // The address of tensor1 should be higher than the address of tensor2 since
  // persistent allocations take place in the tail which grows downward.
  EXPECT_GT(tensor1, tensor2);
}

TEST(MicroAllocatorTest, TestFailAllocatePersistentAnetRuntimeTensor) {
  const anet_runtime::Model* model = anet_runtime::testing::GetSimpleMockModel();
  // MicroAllocator::Create always allocates GreedyMemoryPlanner,
  // SingleArenaBufferAllocator and MicroAllocator objects.
  // Memory available should be <= the sum of the alignments which
  // is < sizeof(AnetRuntimeTensor).
  constexpr size_t kArenaSize = sizeof(anet_runtime::GreedyMemoryPlanner) +
                                alignof(anet_runtime::GreedyMemoryPlanner) +
                                sizeof(anet_runtime::MicroAllocator) +
                                alignof(anet_runtime::MicroAllocator) +
                                sizeof(anet_runtime::SingleArenaBufferAllocator) +
                                alignof(anet_runtime::SingleArenaBufferAllocator) +
                                anet_runtime::MicroArenaBufferAlignment();
  uint8_t arena[kArenaSize];
  anet_runtime::MicroAllocator* allocator =
      anet_runtime::MicroAllocator::Create(arena, sizeof(arena));
  EXPECT_NE(allocator, nullptr);

  AnetRuntimeTensor* tensor1 = allocator->AllocatePersistentAnetRuntimeTensor(
      model, /*subgraph_allocations=*/nullptr, /*tensor_index=*/1,
      /*subgraph_index=*/0);
  EXPECT_EQ(tensor1, nullptr);
}

TEST(MicroAllocatorTest, TestAllocateSingleTempAnetRuntimeTensor) {
  const anet_runtime::Model* model = anet_runtime::testing::GetSimpleMockModel();
  constexpr size_t arena_size = 1024;
  uint8_t arena[arena_size];
  anet_runtime::MicroAllocator* allocator =
      anet_runtime::MicroAllocator::Create(arena, arena_size);
  EXPECT_NE(allocator, nullptr);

  AnetRuntimeTensor* tensor1 = allocator->AllocateTempAnetRuntimeTensor(
      model, /*subgraph_allocations=*/nullptr, /*tensor_index=*/1,
      /*subgraph_index=*/0);
  EXPECT_NE(tensor1, nullptr);
}

TEST(MicroAllocatorTest, TestAllocateChainOfAnetRuntimeTensor) {
  const anet_runtime::Model* model = anet_runtime::testing::GetSimpleMockModel();
  constexpr size_t arena_size = 1024;
  uint8_t arena[arena_size];
  anet_runtime::MicroAllocator* allocator =
      anet_runtime::MicroAllocator::Create(arena, arena_size);
  EXPECT_NE(allocator, nullptr);

  AnetRuntimeTensor* tensor1 = allocator->AllocateTempAnetRuntimeTensor(
      model, /*subgraph_allocations=*/nullptr, /*tensor_index=*/1,
      /*subgraph_index=*/0);
  EXPECT_NE(tensor1, nullptr);

  AnetRuntimeTensor* tensor2 = allocator->AllocateTempAnetRuntimeTensor(
      model, /*subgraph_allocations=*/nullptr, /*tensor_index=*/2,
      /*subgraph_index=*/0);
  EXPECT_NE(tensor2, nullptr);

  // The address of tensor2 should be higher than the address of tensor1
  // (chained allocations):
  EXPECT_GT(tensor2, tensor1);
}

TEST(MicroAllocatorTest, TestAllocateAndDeallocateChainOfAnetRuntimeTensor) {
  const anet_runtime::Model* model = anet_runtime::testing::GetSimpleMockModel();
  constexpr size_t arena_size = 1024;
  uint8_t arena[arena_size];
  anet_runtime::MicroAllocator* allocator =
      anet_runtime::MicroAllocator::Create(arena, arena_size);
  EXPECT_NE(allocator, nullptr);

  AnetRuntimeTensor* tensor1 = allocator->AllocateTempAnetRuntimeTensor(
      model, /*subgraph_allocations=*/nullptr, /*tensor_index=*/1,
      /*subgraph_index=*/0);
  EXPECT_NE(tensor1, nullptr);

  AnetRuntimeTensor* tensor2 = allocator->AllocateTempAnetRuntimeTensor(
      model, /*subgraph_allocations=*/nullptr, /*tensor_index=*/2,
      /*subgraph_index=*/0);
  EXPECT_NE(tensor2, nullptr);

  // The address of tensor2 should be higher than the address of tensor1
  // (chained allocations):
  EXPECT_GT(tensor2, tensor1);

  // Deallocate only one temp AnetRuntimeTensor does not deallocate all temp buffers.
  allocator->DeallocateTempAnetRuntimeTensor(tensor1);
  EXPECT_FALSE(allocator->IsAllTempDeallocated());

  // Deallocate both temp AnetRuntimeTensor deallocate all temp buffers.
  allocator->DeallocateTempAnetRuntimeTensor(tensor2);
  EXPECT_TRUE(allocator->IsAllTempDeallocated());
}

TEST(MicroAllocatorTest, TestAllocateAndDeallocateTempBuffer) {
  constexpr size_t arena_size = 1024;
  uint8_t arena[arena_size];
  anet_runtime::MicroAllocator* allocator =
      anet_runtime::MicroAllocator::Create(arena, arena_size);
  EXPECT_NE(allocator, nullptr);
  EXPECT_TRUE(allocator->IsAllTempDeallocated());
  uint8_t* buffer1 =
      allocator->AllocateTempBuffer(10, anet_runtime::MicroArenaBufferAlignment());
  EXPECT_NE(buffer1, nullptr);
  EXPECT_FALSE(allocator->IsAllTempDeallocated());
  allocator->DeallocateTempBuffer(buffer1);
  EXPECT_TRUE(allocator->IsAllTempDeallocated());
}

TEST(MicroAllocatorTest, TestAllocateAnetRuntimeTensorWithReset) {
  const anet_runtime::Model* model = anet_runtime::testing::GetSimpleMockModel();
  constexpr size_t arena_size = 1024;
  uint8_t arena[arena_size];
  anet_runtime::MicroAllocator* allocator =
      anet_runtime::MicroAllocator::Create(arena, arena_size);
  EXPECT_NE(allocator, nullptr);

  AnetRuntimeTensor* tensor1 = allocator->AllocateTempAnetRuntimeTensor(
      model, /*subgraph_allocations=*/nullptr, /*tensor_index=*/1,
      /*subgraph_index=*/0);
  EXPECT_NE(tensor1, nullptr);

  allocator->DeallocateTempAnetRuntimeTensor(tensor1);

  allocator->ResetTempAllocations();

  AnetRuntimeTensor* tensor2 = allocator->AllocateTempAnetRuntimeTensor(
      model, /*subgraph_allocations=*/nullptr, /*tensor_index=*/2,
      /*subgraph_index=*/0);
  EXPECT_NE(tensor2, nullptr);

  // The address of tensor2 should be equal than the address of tensor1 since
  // allocations were not chained:
  EXPECT_EQ(tensor2, tensor1);
}

TEST(MicroAllocatorTest, TestOperatorInputsNotInSubgraphInputs) {
  constexpr int number_tensors = 5;
  anet_runtime::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::testing::GetTestingOpResolver(op_resolver));
  const int32_t metadata_buffer[anet_runtime::testing::kOfflinePlannerHeaderSize +
                                number_tensors] = {/*version=*/1,
                                                   /*subgraph=*/0,
                                                   number_tensors,
                                                   /*t0=*/0,
                                                   /*t1=*/0,
                                                   /*t2=*/0,
                                                   /*t3=*/48,
                                                   /*t4=*/-1};

  constexpr int number_connections = 2;
  anet_runtime::testing::NodeConnection node_list[number_connections] = {
      {// t0: input (actual input part of subgraph inputs as
       // well as operator inputs)
       // t1: scratch1 (only in operator inputs)
       // t2: scratch2 (only in operator inputs)
       {anet_runtime::testing::t0, anet_runtime::testing::t1, anet_runtime::testing::t2},
       /*t3: output=*/{anet_runtime::testing::t3}},
      {/*t3: input=*/{anet_runtime::testing::t3},
       /*t4: output=*/{anet_runtime::testing::t4}},
  };

  const anet_runtime::Model* model = anet_runtime::testing::GetModelWithOfflinePlanning(
      number_tensors, metadata_buffer, node_list, number_connections,
      /*Only first tensor (t0) is in subgraph input list=*/1);

  anet_runtime::ScratchBufferHandle* scratch_buffer_handles = nullptr;
  constexpr size_t arena_size = 4096;
  uint8_t arena[arena_size];
  anet_runtime::MicroAllocator* allocator =
      anet_runtime::MicroAllocator::Create(arena, arena_size);

  anet_runtime::SubgraphAllocations* subgraph_allocations =
      allocator->StartModelAllocation(model);
  EXPECT_NE(nullptr, subgraph_allocations);
  EXPECT_EQ(kAnetRuntimeOk,
            allocator->FinishModelAllocation(model, subgraph_allocations,
                                             &scratch_buffer_handles));

  int8_t* start =
      anet_runtime::micro::GetTensorData<int8_t>(&subgraph_allocations[0].tensors[0]);
  EXPECT_EQ(0, anet_runtime::micro::GetTensorData<int8_t>(
                   &subgraph_allocations[0].tensors[0]) -
                   start);
  EXPECT_EQ(0, anet_runtime::micro::GetTensorData<int8_t>(
                   &subgraph_allocations[0].tensors[1]) -
                   start);
  EXPECT_EQ(0, anet_runtime::micro::GetTensorData<int8_t>(
                   &subgraph_allocations[0].tensors[2]) -
                   start);
  EXPECT_EQ(48, anet_runtime::micro::GetTensorData<int8_t>(
                    &subgraph_allocations[0].tensors[3]) -
                    start);
  EXPECT_EQ(0, anet_runtime::micro::GetTensorData<int8_t>(
                   &subgraph_allocations[0].tensors[4]) -
                   start);
}

TEST(MicroAllocatorTest, TestTypicalFirstOpAndSecondOpWithScratchTensors) {
  constexpr int number_tensors = 6;
  anet_runtime::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::testing::GetTestingOpResolver(op_resolver));
  const int32_t metadata_buffer[anet_runtime::testing::kOfflinePlannerHeaderSize +
                                number_tensors] = {/*version=*/1,
                                                   /*subgraph=*/0,
                                                   number_tensors,
                                                   /*t0=*/0,
                                                   /*t1=*/0,
                                                   /*t2=*/0,
                                                   /*t3=*/0,
                                                   /*t4=*/48,
                                                   /*t5=*/-1};

  constexpr int number_connections = 3;
  anet_runtime::testing::NodeConnection node_list[number_connections] = {
      {/*t0: input (subgraph and operator input)=*/{anet_runtime::testing::t0},
       /*t1: output=*/{anet_runtime::testing::t1}},
      {// t1: input
       // t2: scratch1 (only in operator inputs)
       // t3: scratch2 (only in operator inputs)
       {anet_runtime::testing::t1, anet_runtime::testing::t2, anet_runtime::testing::t3},

       /*t4: output=*/{anet_runtime::testing::t4}},
      {/*t4: input=*/{anet_runtime::testing::t4},
       /*t5: output=*/{anet_runtime::testing::t5}},
  };

  const anet_runtime::Model* model = anet_runtime::testing::GetModelWithOfflinePlanning(
      number_tensors, metadata_buffer, node_list, number_connections,
      /*Only first tensor (t0) is in subgraph input list=*/1);

  anet_runtime::ScratchBufferHandle* scratch_buffer_handles = nullptr;
  constexpr size_t arena_size = 4096;
  uint8_t arena[arena_size];
  anet_runtime::MicroAllocator* allocator =
      anet_runtime::MicroAllocator::Create(arena, arena_size);

  anet_runtime::SubgraphAllocations* subgraph_allocations =
      allocator->StartModelAllocation(model);
  EXPECT_NE(nullptr, subgraph_allocations);
  EXPECT_EQ(kAnetRuntimeOk,
            allocator->FinishModelAllocation(model, subgraph_allocations,
                                             &scratch_buffer_handles));

  int8_t* start =
      anet_runtime::micro::GetTensorData<int8_t>(&subgraph_allocations[0].tensors[0]);
  EXPECT_EQ(0, anet_runtime::micro::GetTensorData<int8_t>(
                   &subgraph_allocations[0].tensors[0]) -
                   start);
  EXPECT_EQ(0, anet_runtime::micro::GetTensorData<int8_t>(
                   &subgraph_allocations[0].tensors[1]) -
                   start);
  EXPECT_EQ(0, anet_runtime::micro::GetTensorData<int8_t>(
                   &subgraph_allocations[0].tensors[2]) -
                   start);
  EXPECT_EQ(0, anet_runtime::micro::GetTensorData<int8_t>(
                   &subgraph_allocations[0].tensors[3]) -
                   start);
  EXPECT_EQ(48, anet_runtime::micro::GetTensorData<int8_t>(
                    &subgraph_allocations[0].tensors[4]) -
                    start);
  EXPECT_EQ(0, anet_runtime::micro::GetTensorData<int8_t>(
                   &subgraph_allocations[0].tensors[5]) -
                   start);
}

TEST(MicroAllocatorTest, TestModelWithUnusedTensors) {
  anet_runtime::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::testing::GetTestingOpResolver(op_resolver));

  const anet_runtime::Model* model = anet_runtime::testing::GetModelWithUnusedInputs();

  anet_runtime::ScratchBufferHandle* scratch_buffer_handles = nullptr;
  constexpr size_t arena_size = 4096;
  uint8_t arena[arena_size];
  anet_runtime::MicroAllocator* allocator =
      anet_runtime::MicroAllocator::Create(arena, arena_size);

  anet_runtime::SubgraphAllocations* subgraph_allocations =
      allocator->StartModelAllocation(model);
  EXPECT_NE(nullptr, subgraph_allocations);
  EXPECT_EQ(kAnetRuntimeOk,
            allocator->FinishModelAllocation(model, subgraph_allocations,
                                             &scratch_buffer_handles));

  // Unused input tensor should not occupy any space.
  int8_t* start =
      anet_runtime::micro::GetTensorData<int8_t>(&subgraph_allocations[0].tensors[2]);
  EXPECT_EQ(64, anet_runtime::micro::GetTensorData<int8_t>(
                    &subgraph_allocations[0].tensors[0]) -
                    start);
  EXPECT_EQ(0, anet_runtime::micro::GetTensorData<int8_t>(
                   &subgraph_allocations[0].tensors[1]) -
                   start);
  EXPECT_EQ(0, anet_runtime::micro::GetTensorData<int8_t>(
                   &subgraph_allocations[0].tensors[2]) -
                   start);
  // Unused tensor should not occupy any space.
  EXPECT_EQ(0, anet_runtime::micro::GetTensorData<int8_t>(
                   &subgraph_allocations[0].tensors[3]) -
                   start);
}

TEST(MicroAllocatorTest, TestModelWithUnusedOperatorOutputs) {
  anet_runtime::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::testing::GetTestingOpResolver(op_resolver));

  const anet_runtime::Model* model =
      anet_runtime::testing::GetModelWithUnusedOperatorOutputs();

  anet_runtime::ScratchBufferHandle* scratch_buffer_handles = nullptr;
  constexpr size_t arena_size = 4096;
  uint8_t arena[arena_size];
  anet_runtime::MicroAllocator* allocator =
      anet_runtime::MicroAllocator::Create(arena, arena_size);

  anet_runtime::SubgraphAllocations* subgraph_allocations =
      allocator->StartModelAllocation(model);
  EXPECT_NE(nullptr, subgraph_allocations);
  EXPECT_EQ(kAnetRuntimeOk,
            allocator->FinishModelAllocation(model, subgraph_allocations,
                                             &scratch_buffer_handles));

  // Unused output tensor should have its own allocation.
  int8_t* start =
      anet_runtime::micro::GetTensorData<int8_t>(&subgraph_allocations[0].tensors[1]);
  EXPECT_EQ(64, anet_runtime::micro::GetTensorData<int8_t>(
                    &subgraph_allocations[0].tensors[0]) -
                    start);
  EXPECT_EQ(0, anet_runtime::micro::GetTensorData<int8_t>(
                   &subgraph_allocations[0].tensors[1]) -
                   start);
}

// Manually create an offline plan for the SimpleMockModel. Pass that into the
// interpreter and confirm that the eval tensors' offsets are exactly what was
// specified in the offline plan.
TEST(MicroAllocatorTest,
     TestMockModelAllocationByNonPersistentMemoryPlannerShim) {
  const anet_runtime::Model* model = anet_runtime::testing::GetSimpleMockModel();

  // The simple model has three activation tensors 0, 2, 3, which corresponding
  // to buffer request 0, 1, 2.
  constexpr size_t kBufferEntriesCount = 3;
  constexpr size_t kBufferPlanSize =
      sizeof(anet_runtime::BufferPlan) +
      (kBufferEntriesCount) * sizeof(anet_runtime::BufferDescriptor);
  // The offsets of buffers are chosen to be very different from what the
  // default greedy memory planner would select to reflect that buffers does NOT
  // need to start at offset 0 and in contiguous order. The offsets in a given
  // memory plan just need to meet the 4-byte buffer alignment requirement from
  // the framework side. The memory plan provider guarantees the correctness
  // of the plan for the model.
  constexpr int32_t kOffset0 = 200;
  constexpr int32_t kOffset1 = 64;
  constexpr int32_t kOffset2 = 120;
  // Allocate a memory plan buffer first b/c the struct BufferPlan has a
  // flexible member array.
  uint8_t buffer_plan_arena[kBufferPlanSize];
  anet_runtime::BufferPlan* non_persistent_buffer_plan =
      reinterpret_cast<anet_runtime::BufferPlan*>(buffer_plan_arena);
  non_persistent_buffer_plan->buffer_count = kBufferEntriesCount;
  non_persistent_buffer_plan->buffer_plan_entries[0].offset = kOffset0;
  non_persistent_buffer_plan->buffer_plan_entries[1].offset = kOffset1;
  non_persistent_buffer_plan->buffer_plan_entries[2].offset = kOffset2;

  anet_runtime::NonPersistentMemoryPlannerShim planner(non_persistent_buffer_plan);

  anet_runtime::ScratchBufferHandle* scratch_buffer_handles = nullptr;
  anet_runtime::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::testing::GetTestingOpResolver(op_resolver));
  constexpr size_t arena_size = 1024;
  uint8_t arena[arena_size];
  anet_runtime::MicroAllocator* allocator =
      anet_runtime::MicroAllocator::Create(arena, arena_size, &planner);
  EXPECT_NE(allocator, nullptr);
  anet_runtime::SubgraphAllocations* subgraph_allocations =
      allocator->StartModelAllocation(model);
  EXPECT_NE(nullptr, subgraph_allocations);
  EXPECT_EQ(kAnetRuntimeOk,
            allocator->FinishModelAllocation(model, subgraph_allocations,
                                             &scratch_buffer_handles));

  size_t model_tensor_size = anet_runtime::testing::GetModelTensorCount(model);
  EXPECT_EQ(static_cast<size_t>(4), model_tensor_size);
  anet_runtime::testing::AllocateAndVerifyMockWeightTensor(model, allocator,
                                                     subgraph_allocations, 1);

  AnetRuntimeEvalTensor* eval_tensors = subgraph_allocations[0].tensors;

  // Offset is relative to the arena after the buffer alignment adjustment which
  // happens when MicroAllocator is created.
  uint8_t* aligned_arena =
      anet_runtime::AlignPointerUp(arena, anet_runtime::MicroArenaBufferAlignment());

  EXPECT_EQ(static_cast<uint8_t*>(eval_tensors[0].data.data),
            (aligned_arena + kOffset0));
  EXPECT_EQ(static_cast<uint8_t*>(eval_tensors[2].data.data),
            (aligned_arena + kOffset1));
  EXPECT_EQ(static_cast<uint8_t*>(eval_tensors[3].data.data),
            (aligned_arena + kOffset2));

  // SimpleMockModel has 2 operators:
  anet_runtime::testing::VerifyRegistrationAndNodeAllocation(subgraph_allocations,
                                                       /*count=*/2,
                                                       /*num_subgraphs=*/1);
}

TEST(MicroAllocatorTest, TestMultiSubgraphNumScratchAllocations) {
  // Any test model with multiple subgraphs will suffice
  const anet_runtime::Model* model =
      anet_runtime::testing::GetSimpleModelWithNullInputsAndOutputs();

  constexpr size_t arena_size = 2048 * 2;
  uint8_t arena[arena_size];

  anet_runtime::MicroAllocator* allocator = nullptr;
  anet_runtime::SubgraphAllocations* subgraph_allocations = nullptr;
  anet_runtime::ScratchBufferHandle* scratch_buffer_handles = nullptr;

  // First iteration: no scratch buffers
  allocator = anet_runtime::MicroAllocator::Create(arena, arena_size);
  EXPECT_NE(nullptr, allocator);

  subgraph_allocations = allocator->StartModelAllocation(model);
  EXPECT_NE(nullptr, subgraph_allocations);

  EXPECT_EQ(kAnetRuntimeOk,
            allocator->FinishModelAllocation(model, subgraph_allocations,
                                             &scratch_buffer_handles));

  size_t used_bytes = allocator->used_bytes();

  // Second iteration: the same but request two scratch buffers
  anet_runtime::MicroAllocator::Create(arena, arena_size);
  EXPECT_NE(nullptr, allocator);

  subgraph_allocations = allocator->StartModelAllocation(model);
  EXPECT_NE(nullptr, subgraph_allocations);

  // Request two scratch buffers.
  // They have size 0 because we do not want to affect the memory plan
  const int scratch_subgraph_idx = 0;
  const int scratch_node_idx = 0;
  const size_t scratch_size = 0;
  int buffer_idx1 = -1;
  EXPECT_EQ(kAnetRuntimeOk, allocator->RequestScratchBufferInArena(
                           scratch_size, scratch_subgraph_idx, &buffer_idx1));
  int buffer_idx2 = -1;
  EXPECT_EQ(kAnetRuntimeOk, allocator->RequestScratchBufferInArena(
                           scratch_size, scratch_subgraph_idx, &buffer_idx2));
  EXPECT_EQ(kAnetRuntimeOk,
            allocator->FinishPrepareNodeAllocations(scratch_node_idx));

  EXPECT_EQ(kAnetRuntimeOk,
            allocator->FinishModelAllocation(model, subgraph_allocations,
                                             &scratch_buffer_handles));

  // Check that AllocateScratchBufferHandles was only called once, i.e. only two
  // anet_runtime::ScratchBufferHandle should have been allocated.
  size_t used_bytes_with_scratch = allocator->used_bytes();

  EXPECT_EQ(used_bytes_with_scratch,
            used_bytes + sizeof(anet_runtime::ScratchBufferHandle) * 2);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
