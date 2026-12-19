#include <stdint.h>

#include "anet_runtime/micro/kernels/svdf.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/memory_planner/greedy_memory_planner.h"
#include "anet_runtime/micro/micro_mutable_op_resolver.h"
#include "anet_runtime/micro/models/keyword_scrambled_model_data.h"
#include "anet_runtime/micro/recording_micro_allocator.h"
#include "anet_runtime/micro/recording_micro_interpreter.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"
#include "anet_runtime/micro/testing/test_conv_model.h"

/**
 * Tests to ensure arena memory allocation does not regress by more than 3%.
 */

namespace {

// Ensure memory doesn't expand more that 3%:
constexpr float kAllocationThreshold = 0.03;

// TODO(b/160617245): Record persistent allocations to provide a more accurate
// number here.
constexpr float kAllocationTailMiscCeiling = 2 * 1024;

const bool kIs64BitSystem = (sizeof(void*) == 8);

constexpr int kKeywordModelTensorArenaSize = 22 * 1024;
uint8_t keyword_model_tensor_arena[kKeywordModelTensorArenaSize];

constexpr int kKeywordModelTensorCount = 54;
constexpr int kKeywordModelNodeAndRegistrationCount = 15;

// NOTE: These values are measured on x86-64:
// TODO(b/158651472): Consider auditing these values on non-64 bit systems.
// TODO(b/199414774): use expression for hardcoded constants such as
// kKeywordModelTotalSize.
// Total size contributed by the keyword model excluding the
// RecordingMicroAllocator's overhead
// TODO(b/207157610): replace magic number that depends on OPs
constexpr int kKeywordModelOnlyTotalSize = 14472;
// Tail size contributed by the keyword model excluding the
// RecordingMicroAllocator's overhead
// TODO(b/207157610): replace magic number that depends on OPs
constexpr int kKeywordModelOnlyTailSize = 13800;
constexpr int kKeywordModelPersistentAnetRuntimeTensorDataSize = 128;
constexpr int kKeywordModelHeadSize = 672;
constexpr int kKeywordModelAnetRuntimeTensorVariableBufferDataSize = 10240;
constexpr int kKeywordModelPersistentAnetRuntimeTensorQuantizationData = 64;
constexpr int kKeywordModelOpRuntimeDataSize = 148;

constexpr int kTestConvModelArenaSize = 12 * 1024;
uint8_t test_conv_tensor_arena[kTestConvModelArenaSize];

constexpr int kTestConvModelTensorCount = 15;
constexpr int kTestConvModelNodeAndRegistrationCount = 7;

#if defined(USE_ANET_MICRO_RUNTIME_COMPRESSION)
constexpr int kKeywordModelPersistentBufferDataSize = 920;
#else
constexpr int kKeywordModelPersistentBufferDataSize = 840;
#endif

// NOTE: These values are measured on x86-64:
// TODO(b/158651472): Consider auditing these values on non-64 bit systems.
// Total size contributed by the conv model excluding the
// RecordingMicroAllocator's overhead
// TODO(b/207157610): replace magic number that depends on OPs
constexpr int kTestConvModelOnlyTotalSize = 9576;
// Tail size contributed by the conv model excluding the
// RecordingMicroAllocator's overhead
// TODO(b/207157610): replace magic number that depends on OPs
constexpr int kTestConvModelOnlyTailSize = 1832;
constexpr int kTestConvModelPersistentAnetRuntimeTensorDataSize = 128;
constexpr int kTestConvModelPersistentBufferDataSize = 748;
constexpr int kTestConvModelHeadSize = 7744;
constexpr int kTestConvModelOpRuntimeDataSize = 136;
constexpr int kTestConvModelPersistentAnetRuntimeTensorQuantizationData = 0;

struct ModelAllocationThresholds {
  size_t tensor_count = 0;
  size_t node_and_registration_count = 0;
  size_t total_alloc_size = 0;
  size_t head_alloc_size = 0;
  size_t tail_alloc_size = 0;
  size_t tensor_variable_buffer_data_size = 0;
  size_t persistent_anet_runtime_tensor_data_size = 0;
  size_t persistent_anet_runtime_tensor_quantization_data_size = 0;
  size_t op_runtime_data_size = 0;
  size_t persistent_buffer_data = 0;
};

void EnsureAllocatedSizeThreshold(const char* allocation_type, size_t actual,
                                  size_t expected) {
  // TODO(b/158651472): Better auditing of non-64 bit systems:
  if (kIs64BitSystem) {
    // 64-bit systems should check floor and ceiling to catch memory savings:
    EXPECT_NEAR(actual, expected, expected * kAllocationThreshold);
  } else {
    // Non-64 bit systems should just expect allocation does not exceed the
    // ceiling:
    EXPECT_LE(actual, expected + expected * kAllocationThreshold);
  }
}

void ValidateModelAllocationThresholds(
    const anet_runtime::RecordingMicroAllocator& allocator,
    const ModelAllocationThresholds& thresholds) {
  MicroPrintf("Overhead from RecordingMicroAllocator is %d",
              anet_runtime::RecordingMicroAllocator::GetDefaultTailUsage());
  allocator.PrintAllocations();

  EnsureAllocatedSizeThreshold(
      "Total", allocator.GetSimpleMemoryAllocator()->GetUsedBytes(),
      thresholds.total_alloc_size);
  EnsureAllocatedSizeThreshold(
      "Head", allocator.GetSimpleMemoryAllocator()->GetNonPersistentUsedBytes(),
      thresholds.head_alloc_size);
  EnsureAllocatedSizeThreshold(
      "Tail", allocator.GetSimpleMemoryAllocator()->GetPersistentUsedBytes(),
      thresholds.tail_alloc_size);
  EnsureAllocatedSizeThreshold(
      "AnetRuntimeEvalTensor",
      allocator
          .GetRecordedAllocation(
              anet_runtime::RecordedAllocationType::kAnetRuntimeEvalTensorData)
          .used_bytes,
      sizeof(AnetRuntimeEvalTensor) * thresholds.tensor_count);
  EnsureAllocatedSizeThreshold(
      "VariableBufferData",
      allocator
          .GetRecordedAllocation(
              anet_runtime::RecordedAllocationType::kAnetRuntimeTensorVariableBufferData)
          .used_bytes,
      thresholds.tensor_variable_buffer_data_size);
  EnsureAllocatedSizeThreshold(
      "PersistentAnetRuntimeTensor",
      allocator
          .GetRecordedAllocation(
              anet_runtime::RecordedAllocationType::kPersistentAnetRuntimeTensorData)
          .used_bytes,
      thresholds.persistent_anet_runtime_tensor_data_size);
  EnsureAllocatedSizeThreshold(
      "PersistentAnetRuntimeTensorQuantizationData",
      allocator
          .GetRecordedAllocation(anet_runtime::RecordedAllocationType::
                                     kPersistentAnetRuntimeTensorQuantizationData)
          .used_bytes,
      thresholds.persistent_anet_runtime_tensor_quantization_data_size);
  EnsureAllocatedSizeThreshold(
      "PersistentBufferData",
      allocator
          .GetRecordedAllocation(
              anet_runtime::RecordedAllocationType::kPersistentBufferData)
          .used_bytes,
      thresholds.persistent_buffer_data);
  EnsureAllocatedSizeThreshold(
      "NodeAndRegistration",
      allocator
          .GetRecordedAllocation(
              anet_runtime::RecordedAllocationType::kNodeAndRegistrationArray)
          .used_bytes,
      sizeof(anet_runtime::NodeAndRegistration) *
          thresholds.node_and_registration_count);

  // Ensure tail allocation recording is not missing any large chunks:
  size_t tail_est_length = sizeof(AnetRuntimeEvalTensor) * thresholds.tensor_count +
                           thresholds.tensor_variable_buffer_data_size +
                           sizeof(anet_runtime::NodeAndRegistration) *
                               thresholds.node_and_registration_count +
                           thresholds.op_runtime_data_size;
  EXPECT_LE(thresholds.tail_alloc_size - tail_est_length,
            kAllocationTailMiscCeiling);
}

}  // namespace

TEST(MemoryArenaThresholdTest, TestKeywordModelMemoryThreshold) {
  anet_runtime::MicroMutableOpResolver<4> op_resolver;
  EXPECT_EQ(
      op_resolver.AddFullyConnected(anet_runtime::Register_FULLY_CONNECTED_INT8()),
      kAnetRuntimeOk);
  EXPECT_EQ(op_resolver.AddQuantize(), kAnetRuntimeOk);
  EXPECT_EQ(op_resolver.AddSoftmax(anet_runtime::Register_SOFTMAX_INT8_INT16()),
            kAnetRuntimeOk);
  EXPECT_EQ(op_resolver.AddSvdf(anet_runtime::Register_SVDF_INT8()), kAnetRuntimeOk);
  anet_runtime::RecordingMicroInterpreter interpreter(
      anet_runtime::GetModel(g_keyword_scrambled_model_data), op_resolver,
      keyword_model_tensor_arena, kKeywordModelTensorArenaSize);

  interpreter.AllocateTensors();

  ModelAllocationThresholds thresholds;
  thresholds.tensor_count = kKeywordModelTensorCount;
  thresholds.node_and_registration_count =
      kKeywordModelNodeAndRegistrationCount;
  thresholds.total_alloc_size =
      kKeywordModelOnlyTotalSize +
      anet_runtime::RecordingMicroAllocator::GetDefaultTailUsage();
  thresholds.head_alloc_size = kKeywordModelHeadSize;
  thresholds.tail_alloc_size =
      kKeywordModelOnlyTailSize +
      anet_runtime::RecordingMicroAllocator::GetDefaultTailUsage();
  thresholds.tensor_variable_buffer_data_size =
      kKeywordModelAnetRuntimeTensorVariableBufferDataSize;
  thresholds.op_runtime_data_size = kKeywordModelOpRuntimeDataSize;
  thresholds.persistent_buffer_data = kKeywordModelPersistentBufferDataSize;
  thresholds.persistent_anet_runtime_tensor_data_size =
      kKeywordModelPersistentAnetRuntimeTensorDataSize;
  thresholds.persistent_anet_runtime_tensor_quantization_data_size =
      kKeywordModelPersistentAnetRuntimeTensorQuantizationData;

  ValidateModelAllocationThresholds(interpreter.GetMicroAllocator(),
                                    thresholds);
}

TEST(MemoryArenaThresholdTest, TestConvModelMemoryThreshold) {
  anet_runtime::MicroMutableOpResolver<6> op_resolver;
  EXPECT_EQ(op_resolver.AddConv2D(), kAnetRuntimeOk);
  EXPECT_EQ(op_resolver.AddQuantize(), kAnetRuntimeOk);
  EXPECT_EQ(op_resolver.AddMaxPool2D(), kAnetRuntimeOk);
  EXPECT_EQ(op_resolver.AddReshape(), kAnetRuntimeOk);
  EXPECT_EQ(op_resolver.AddFullyConnected(), kAnetRuntimeOk);
  EXPECT_EQ(op_resolver.AddDequantize(), kAnetRuntimeOk);

  anet_runtime::RecordingMicroInterpreter interpreter(
      anet_runtime::GetModel(kTestConvModelData), op_resolver, test_conv_tensor_arena,
      kTestConvModelArenaSize);

  interpreter.AllocateTensors();

  ModelAllocationThresholds thresholds;
  thresholds.tensor_count = kTestConvModelTensorCount;
  thresholds.node_and_registration_count =
      kTestConvModelNodeAndRegistrationCount;
  thresholds.total_alloc_size =
      kTestConvModelOnlyTotalSize +
      anet_runtime::RecordingMicroAllocator::GetDefaultTailUsage();
  thresholds.head_alloc_size = kTestConvModelHeadSize;
  thresholds.tail_alloc_size =
      kTestConvModelOnlyTailSize +
      anet_runtime::RecordingMicroAllocator::GetDefaultTailUsage();
  thresholds.op_runtime_data_size = kTestConvModelOpRuntimeDataSize;
  thresholds.persistent_buffer_data = kTestConvModelPersistentBufferDataSize;
  thresholds.persistent_anet_runtime_tensor_data_size =
      kTestConvModelPersistentAnetRuntimeTensorDataSize;
  thresholds.persistent_anet_runtime_tensor_quantization_data_size =
      kTestConvModelPersistentAnetRuntimeTensorQuantizationData;

  ValidateModelAllocationThresholds(interpreter.GetMicroAllocator(),
                                    thresholds);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
