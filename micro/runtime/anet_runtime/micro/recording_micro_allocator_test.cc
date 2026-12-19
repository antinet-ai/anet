#include "anet_runtime/micro/recording_micro_allocator.h"

#include "anet_runtime/micro/micro_allocator.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"
#include "anet_runtime/micro/testing/test_conv_model.h"

#define ANET_RUNTIME_TENSOR_STRUCT_SIZE sizeof(AnetRuntimeTensor)
#define ANET_RUNTIME_EVAL_TENSOR_STRUCT_SIZE sizeof(AnetRuntimeEvalTensor)
#define ANET_RUNTIME_AFFINE_QUANTIZATION_SIZE sizeof(AnetRuntimeAffineQuantization)
#define NODE_AND_REGISTRATION_STRUCT_SIZE sizeof(anet_runtime::NodeAndRegistration)

// TODO(b/158303868): Move tests into anonymous namespace.
namespace {

constexpr int kTestConvArenaSize = 1024 * 12;

}  // namespace

TEST(RecordingMicroAllocatorTest, TestRecordsAnetRuntimeEvalTensorArrayData) {
  anet_runtime::ScratchBufferHandle* scratch_buffer_handles = nullptr;
  anet_runtime::testing::TestingOpResolver ops_resolver;
  const anet_runtime::Model* model = anet_runtime::GetModel(kTestConvModelData);
  uint8_t arena[kTestConvArenaSize];

  anet_runtime::RecordingMicroAllocator* micro_allocator =
      anet_runtime::RecordingMicroAllocator::Create(arena, kTestConvArenaSize);
  // TODO(b/158102673): ugly workaround for not having fatal assertions. Same
  // throughout this file.
  ASSERT_NE(micro_allocator, nullptr);

  anet_runtime::SubgraphAllocations* subgraph_allocations =
      micro_allocator->StartModelAllocation(model);
  ASSERT_NE(subgraph_allocations, nullptr);

  AnetRuntimeStatus status = micro_allocator->FinishModelAllocation(
      model, subgraph_allocations, &scratch_buffer_handles);
  ASSERT_EQ(status, kAnetRuntimeOk);

  micro_allocator->PrintAllocations();

  anet_runtime::RecordedAllocation recorded_allocation =
      micro_allocator->GetRecordedAllocation(
          anet_runtime::RecordedAllocationType::kAnetRuntimeEvalTensorData);

  micro_allocator->PrintAllocations();

  size_t tensors_count = anet_runtime::testing::GetModelTensorCount(model);

  EXPECT_EQ(recorded_allocation.count, tensors_count);
  EXPECT_EQ(recorded_allocation.requested_bytes,
            tensors_count * ANET_RUNTIME_EVAL_TENSOR_STRUCT_SIZE);
  EXPECT_GE(recorded_allocation.used_bytes,
            tensors_count * ANET_RUNTIME_EVAL_TENSOR_STRUCT_SIZE);
}

TEST(RecordingMicroAllocatorTest, TestRecordsNodeAndRegistrationArrayData) {
  anet_runtime::ScratchBufferHandle* scratch_buffer_handles = nullptr;
  anet_runtime::testing::TestingOpResolver ops_resolver;
  const anet_runtime::Model* model = anet_runtime::GetModel(kTestConvModelData);
  uint8_t arena[kTestConvArenaSize];

  anet_runtime::RecordingMicroAllocator* micro_allocator =
      anet_runtime::RecordingMicroAllocator::Create(arena, kTestConvArenaSize);
  ASSERT_NE(micro_allocator, nullptr);

  anet_runtime::SubgraphAllocations* subgraph_allocations =
      micro_allocator->StartModelAllocation(model);
  ASSERT_NE(nullptr, subgraph_allocations);

  AnetRuntimeStatus status = micro_allocator->FinishModelAllocation(
      model, subgraph_allocations, &scratch_buffer_handles);
  ASSERT_EQ(status, kAnetRuntimeOk);

  size_t num_ops = model->subgraphs()->Get(0)->operators()->size();
  anet_runtime::RecordedAllocation recorded_allocation =
      micro_allocator->GetRecordedAllocation(
          anet_runtime::RecordedAllocationType::kNodeAndRegistrationArray);

  EXPECT_EQ(recorded_allocation.count, num_ops);
  EXPECT_EQ(recorded_allocation.requested_bytes,
            num_ops * NODE_AND_REGISTRATION_STRUCT_SIZE);
  EXPECT_GE(recorded_allocation.used_bytes,
            num_ops * NODE_AND_REGISTRATION_STRUCT_SIZE);
}

TEST(RecordingMicroAllocatorTest, TestRecordsMultiTenantAllocations) {
  anet_runtime::ScratchBufferHandle* scratch_buffer_handles = nullptr;
  anet_runtime::testing::TestingOpResolver ops_resolver;
  const anet_runtime::Model* model = anet_runtime::GetModel(kTestConvModelData);

  // Double the arena size to allocate two models inside of it:
  uint8_t arena[kTestConvArenaSize * 2];

  AnetRuntimeStatus status;

  anet_runtime::RecordingMicroAllocator* micro_allocator =
      anet_runtime::RecordingMicroAllocator::Create(arena, kTestConvArenaSize * 2);
  ASSERT_NE(micro_allocator, nullptr);

  // First allocation with the model in the arena:
  anet_runtime::SubgraphAllocations* subgraph_allocations =
      micro_allocator->StartModelAllocation(model);
  ASSERT_NE(nullptr, subgraph_allocations);

  status = micro_allocator->FinishModelAllocation(model, subgraph_allocations,
                                                  &scratch_buffer_handles);
  ASSERT_EQ(status, kAnetRuntimeOk);

  // Second allocation with the same model in the arena:
  subgraph_allocations = micro_allocator->StartModelAllocation(model);
  ASSERT_NE(nullptr, subgraph_allocations);

  status = kAnetRuntimeOk, micro_allocator->FinishModelAllocation(
                          model, subgraph_allocations, &scratch_buffer_handles);
  ASSERT_EQ(status, kAnetRuntimeOk);

  size_t tensors_count = anet_runtime::testing::GetModelTensorCount(model);

  anet_runtime::RecordedAllocation recorded_allocation =
      micro_allocator->GetRecordedAllocation(
          anet_runtime::RecordedAllocationType::kAnetRuntimeEvalTensorData);

  // Node and tensor arrays must be allocated as well as each node and tensor.
  EXPECT_EQ(recorded_allocation.count, tensors_count * 2);
  EXPECT_EQ(recorded_allocation.requested_bytes,
            tensors_count * ANET_RUNTIME_EVAL_TENSOR_STRUCT_SIZE * 2);
  EXPECT_GE(recorded_allocation.used_bytes,
            tensors_count * ANET_RUNTIME_EVAL_TENSOR_STRUCT_SIZE * 2);
}

TEST(RecordingMicroAllocatorTest, TestRecordsPersistentAnetRuntimeTensorData) {
  const anet_runtime::Model* model = anet_runtime::GetModel(kTestConvModelData);
  uint8_t arena[kTestConvArenaSize];

  anet_runtime::RecordingMicroAllocator* micro_allocator =
      anet_runtime::RecordingMicroAllocator::Create(arena, kTestConvArenaSize);
  ASSERT_NE(micro_allocator, nullptr);

  AnetRuntimeTensor* tensor = micro_allocator->AllocatePersistentAnetRuntimeTensor(
      model, /*subgraph_allocations=*/nullptr, 0, 0);
  ASSERT_NE(tensor, nullptr);

  anet_runtime::RecordedAllocation recorded_allocation =
      micro_allocator->GetRecordedAllocation(
          anet_runtime::RecordedAllocationType::kPersistentAnetRuntimeTensorData);

  EXPECT_EQ(recorded_allocation.count, static_cast<size_t>(1));
  EXPECT_EQ(recorded_allocation.requested_bytes, ANET_RUNTIME_TENSOR_STRUCT_SIZE);
  EXPECT_GE(recorded_allocation.used_bytes, ANET_RUNTIME_TENSOR_STRUCT_SIZE);
}

TEST(RecordingMicroAllocatorTest,
     TestRecordsPersistentAnetRuntimeTensorQuantizationData) {
  const anet_runtime::Model* model = anet_runtime::GetModel(kTestConvModelData);
  uint8_t arena[kTestConvArenaSize];

  anet_runtime::RecordingMicroAllocator* micro_allocator =
      anet_runtime::RecordingMicroAllocator::Create(arena, kTestConvArenaSize);
  ASSERT_NE(micro_allocator, nullptr);

  AnetRuntimeTensor* tensor = micro_allocator->AllocatePersistentAnetRuntimeTensor(
      model, /*subgraph_allocations=*/nullptr, 0, 0);
  ASSERT_NE(tensor, nullptr);

  // Walk the model subgraph to find all tensors with quantization params and
  // keep a tally.
  size_t quantized_channel_bytes = 0;
  const anet_runtime::Tensor* cur_tensor =
      model->subgraphs()->Get(0)->tensors()->Get(0);
  const anet_runtime::QuantizationParameters* quantization_params =
      cur_tensor->quantization();
  if (quantization_params && quantization_params->scale() &&
      quantization_params->scale()->size() > 0 &&
      quantization_params->zero_point() &&
      quantization_params->zero_point()->size() > 0) {
    size_t num_channels = quantization_params->scale()->size();
    quantized_channel_bytes += AnetRuntimeIntArrayGetSizeInBytes(num_channels);
  }

  // Calculate the expected allocation bytes with subgraph quantization data:
  size_t expected_requested_bytes =
      ANET_RUNTIME_AFFINE_QUANTIZATION_SIZE + quantized_channel_bytes;

  anet_runtime::RecordedAllocation recorded_allocation =
      micro_allocator->GetRecordedAllocation(
          anet_runtime::RecordedAllocationType::
              kPersistentAnetRuntimeTensorQuantizationData);

  // Each quantized tensors has 2 mallocs (quant struct, zero point dimensions):
  EXPECT_EQ(recorded_allocation.count, static_cast<size_t>(2));
  EXPECT_EQ(recorded_allocation.requested_bytes, expected_requested_bytes);
  EXPECT_GE(recorded_allocation.used_bytes, expected_requested_bytes);
}

TEST(RecordingMicroAllocatorTest, TestRecordsPersistentBufferData) {
  uint8_t arena[kTestConvArenaSize];

  anet_runtime::RecordingMicroAllocator* micro_allocator =
      anet_runtime::RecordingMicroAllocator::Create(arena, kTestConvArenaSize);
  ASSERT_NE(micro_allocator, nullptr);

  void* buffer = micro_allocator->AllocatePersistentBuffer(/*bytes=*/100);
  ASSERT_NE(buffer, nullptr);

  anet_runtime::RecordedAllocation recorded_allocation =
      micro_allocator->GetRecordedAllocation(
          anet_runtime::RecordedAllocationType::kPersistentBufferData);

  EXPECT_EQ(recorded_allocation.count, static_cast<size_t>(1));
  EXPECT_EQ(recorded_allocation.requested_bytes, static_cast<size_t>(100));
  EXPECT_GE(recorded_allocation.used_bytes, static_cast<size_t>(100));

  buffer = micro_allocator->AllocatePersistentBuffer(/*bytes=*/50);
  ASSERT_NE(buffer, nullptr);

  recorded_allocation = micro_allocator->GetRecordedAllocation(
      anet_runtime::RecordedAllocationType::kPersistentBufferData);

  EXPECT_EQ(recorded_allocation.count, static_cast<size_t>(2));
  EXPECT_EQ(recorded_allocation.requested_bytes, static_cast<size_t>(150));
  EXPECT_GE(recorded_allocation.used_bytes, static_cast<size_t>(150));
}

TEST(RecordingMicroAllocatorTest, TestMultiSubgraphModel) {
  anet_runtime::ScratchBufferHandle* scratch_buffer_handles = nullptr;
  anet_runtime::testing::TestingOpResolver ops_resolver;
  const anet_runtime::Model* model =
      anet_runtime::testing::GetSimpleModelWithNullInputsAndOutputs();
  const int arena_size = 2048;

  uint8_t arena[arena_size];

  anet_runtime::RecordingMicroAllocator* micro_allocator =
      anet_runtime::RecordingMicroAllocator::Create(arena, arena_size);
  ASSERT_NE(micro_allocator, nullptr);

  anet_runtime::SubgraphAllocations* subgraph_allocations =
      micro_allocator->StartModelAllocation(model);
  ASSERT_NE(nullptr, subgraph_allocations);

  AnetRuntimeStatus status = micro_allocator->FinishModelAllocation(
      model, subgraph_allocations, &scratch_buffer_handles);
  ASSERT_EQ(status, kAnetRuntimeOk);

  size_t num_ops = 0;
  size_t num_tensors = 0;
  for (size_t subgraph_idx = 0; subgraph_idx < model->subgraphs()->size();
       subgraph_idx++) {
    const anet_runtime::SubGraph* subgraph = model->subgraphs()->Get(subgraph_idx);
    num_ops += subgraph->operators()->size();
    num_tensors += subgraph->tensors()->size();
  }

  anet_runtime::RecordedAllocation recorded_allocation =
      micro_allocator->GetRecordedAllocation(
          anet_runtime::RecordedAllocationType::kNodeAndRegistrationArray);

  EXPECT_EQ(recorded_allocation.count, num_ops);
  EXPECT_EQ(recorded_allocation.requested_bytes,
            num_ops * NODE_AND_REGISTRATION_STRUCT_SIZE);
  EXPECT_GE(recorded_allocation.used_bytes,
            num_ops * NODE_AND_REGISTRATION_STRUCT_SIZE);

  recorded_allocation = micro_allocator->GetRecordedAllocation(
      anet_runtime::RecordedAllocationType::kAnetRuntimeEvalTensorData);

  EXPECT_EQ(recorded_allocation.count, num_tensors);
  EXPECT_EQ(recorded_allocation.requested_bytes,
            num_tensors * ANET_RUNTIME_EVAL_TENSOR_STRUCT_SIZE);
  EXPECT_GE(recorded_allocation.used_bytes,
            num_tensors * ANET_RUNTIME_EVAL_TENSOR_STRUCT_SIZE);
}

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

TEST(RecordingMicroAllocatorTest, TestCompressedModel) {
  anet_runtime::ScratchBufferHandle* scratch_buffer_handles = nullptr;
  anet_runtime::testing::TestingOpResolver ops_resolver;
  const anet_runtime::Model* model = anet_runtime::testing::GetSimpleMockModelCompressed();
  const int arena_size = 2048;

  uint8_t arena[arena_size];

  anet_runtime::RecordingMicroAllocator* micro_allocator =
      anet_runtime::RecordingMicroAllocator::Create(arena, arena_size);
  EXPECT_NE(micro_allocator, nullptr);

  anet_runtime::SubgraphAllocations* subgraph_allocations =
      micro_allocator->StartModelAllocation(model);
  EXPECT_NE(nullptr, subgraph_allocations);

  AnetRuntimeStatus status = micro_allocator->FinishModelAllocation(
      model, subgraph_allocations, &scratch_buffer_handles);
  ASSERT_EQ(status, kAnetRuntimeOk);

  micro_allocator->PrintAllocations();

  size_t count_compression_allocations = 0;
  size_t size_compression_allocations = 0;
  for (size_t subgraph_idx = 0; subgraph_idx < model->subgraphs()->size();
       subgraph_idx++) {
    const anet_runtime::CompressionTensorData** ctl =
        subgraph_allocations[subgraph_idx].compressed.tensors;
    if (ctl == nullptr) {
      continue;
    }
    const anet_runtime::SubGraph* subgraph = model->subgraphs()->Get(subgraph_idx);
    const size_t num_tensors = subgraph->tensors()->size();
    for (size_t i = 0; i < num_tensors; i++) {
      if (ctl[i] != nullptr) {
        count_compression_allocations++;
        size_compression_allocations += sizeof(anet_runtime::CompressionTensorData);
        count_compression_allocations++;
        size_compression_allocations += sizeof(anet_runtime::LookupTableData);
      }
    }
    // Add the CompressionTensorData array
    count_compression_allocations++;
    size_compression_allocations +=
        num_tensors * sizeof(anet_runtime::CompressionTensorData*);
  }

  anet_runtime::RecordedAllocation recorded_allocation =
      micro_allocator->GetRecordedAllocation(
          anet_runtime::RecordedAllocationType::kCompressionData);

  EXPECT_EQ(recorded_allocation.count, count_compression_allocations);
  EXPECT_EQ(recorded_allocation.requested_bytes, size_compression_allocations);
  EXPECT_GE(recorded_allocation.used_bytes, size_compression_allocations);
}

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

// TODO(b/158124094): Find a way to audit OpData allocations on
// cross-architectures.

ANET_RUNTIME_MICRO_TESTS_MAIN
