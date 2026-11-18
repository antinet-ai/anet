#include "anet_runtime/micro/micro_interpreter_context.h"

#include <cstdint>
#include <utility>

#include "anet_runtime/micro/kernels/decode_state.h"
#include "anet_runtime/micro/micro_allocator.h"
#include "anet_runtime/micro/micro_arena_constants.h"
#include "anet_runtime/micro/micro_interpreter_graph.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

using ::anet_runtime::testing::IntArrayFromInts;

namespace anet_runtime {
namespace {

anet_runtime::MicroInterpreterContext CreateMicroInterpreterContext() {
  // Some targets do not support dynamic memory (i.e., no malloc or new), thus,
  // the test need to place non-transient memories in static variables. This is
  // safe because tests are guaranteed to run serially.
  constexpr size_t kArenaSize = 1024;
  alignas(16) static uint8_t tensor_arena[kArenaSize];

  const anet_runtime::Model* model = anet_runtime::testing::GetSimpleMockModel();
  MicroAllocator* micro_allocator =
      MicroAllocator::Create(tensor_arena, kArenaSize);
  static MicroInterpreterGraph micro_graph(nullptr, nullptr, nullptr, nullptr);

  anet_runtime::MicroInterpreterContext micro_context(micro_allocator, model,
                                                &micro_graph);
  return micro_context;
}

// Test structure for external context payload.
struct TestExternalContextPayloadData {
  // Opaque blob
  alignas(4) uint8_t blob_data[128];
};
}  // namespace
}  // namespace anet_runtime

// Ensures that a regular set and get pair works ok during state kInvoke.
TEST(MicroInterpreterContextTest, TestSetGetExternalContextSuccessInvoke) {
  anet_runtime::MicroInterpreterContext micro_context =
      anet_runtime::CreateMicroInterpreterContext();
  micro_context.SetInterpreterState(
      anet_runtime::MicroInterpreterContext::InterpreterState::kInvoke);

  anet_runtime::TestExternalContextPayloadData payload;
  EXPECT_EQ(kAnetRuntimeOk, micro_context.set_external_context(&payload));

  anet_runtime::TestExternalContextPayloadData* returned_external_context =
      reinterpret_cast<anet_runtime::TestExternalContextPayloadData*>(
          micro_context.external_context());

  // What is returned should be the same as what is set.
  EXPECT_EQ(returned_external_context, &payload);
}

// Ensures that a regular set and get pair works ok during state kInit.
TEST(MicroInterpreterContextTest, TestSetGetExternalContextSuccessInit) {
  anet_runtime::MicroInterpreterContext micro_context =
      anet_runtime::CreateMicroInterpreterContext();
  micro_context.SetInterpreterState(
      anet_runtime::MicroInterpreterContext::InterpreterState::kInit);

  anet_runtime::TestExternalContextPayloadData payload;
  EXPECT_EQ(kAnetRuntimeOk, micro_context.set_external_context(&payload));

  anet_runtime::TestExternalContextPayloadData* returned_external_context =
      reinterpret_cast<anet_runtime::TestExternalContextPayloadData*>(
          micro_context.external_context());

  // What is returned should be the same as what is set.
  EXPECT_EQ(returned_external_context, &payload);
}

TEST(MicroInterpreterContextTest,
     TestGetExternalContextWithoutSetShouldReturnNull) {
  anet_runtime::MicroInterpreterContext micro_context =
      anet_runtime::CreateMicroInterpreterContext();

  void* returned_external_context = micro_context.external_context();

  // Return a null if nothing is set before.
  EXPECT_EQ(returned_external_context, nullptr);
}

TEST(MicroInterpreterContextTest, TestSetExternalContextCanOnlyBeCalledOnce) {
  anet_runtime::MicroInterpreterContext micro_context =
      anet_runtime::CreateMicroInterpreterContext();
  micro_context.SetInterpreterState(
      anet_runtime::MicroInterpreterContext::InterpreterState::kPrepare);
  anet_runtime::TestExternalContextPayloadData payload;

  EXPECT_EQ(kAnetRuntimeOk, micro_context.set_external_context(&payload));

  // Another set should fail.
  EXPECT_EQ(kAnetRuntimeError, micro_context.set_external_context(&payload));

  // Null set should fail.
  EXPECT_EQ(kAnetRuntimeError, micro_context.set_external_context(nullptr));
  anet_runtime::TestExternalContextPayloadData* returned_external_context =
      reinterpret_cast<anet_runtime::TestExternalContextPayloadData*>(
          micro_context.external_context());
  // Payload should be unchanged.
  EXPECT_EQ(&payload, returned_external_context);
}

TEST(MicroInterpreterContextTest, TestSetExternalContextToNullShouldFail) {
  anet_runtime::MicroInterpreterContext micro_context =
      anet_runtime::CreateMicroInterpreterContext();
  micro_context.SetInterpreterState(
      anet_runtime::MicroInterpreterContext::InterpreterState::kPrepare);
  EXPECT_EQ(kAnetRuntimeError, micro_context.set_external_context(nullptr));
}

TEST(MicroInterpreterContextTest, TestGetTempInputTensor) {
  anet_runtime::MicroInterpreterContext micro_context =
      anet_runtime::CreateMicroInterpreterContext();

  AnetRuntimeNode node;
  int input_data[] = {2, 0, 1};
  node.inputs = IntArrayFromInts(input_data);

  AnetRuntimeTensor* input1 = micro_context.AllocateTempInputTensor(&node, 0);
  EXPECT_TRUE(input1 != nullptr);
  micro_context.DeallocateTempAnetRuntimeTensor(input1);

  AnetRuntimeTensor* input2 = micro_context.AllocateTempInputTensor(&node, 1);
  EXPECT_TRUE(input2 != nullptr);
  micro_context.DeallocateTempAnetRuntimeTensor(input2);

  AnetRuntimeTensor* invalid_input = micro_context.AllocateTempInputTensor(&node, 2);
  EXPECT_TRUE(invalid_input == nullptr);
}

TEST(MicroInterpreterContextTest, TestGetTempOutputTensor) {
  anet_runtime::MicroInterpreterContext micro_context =
      anet_runtime::CreateMicroInterpreterContext();

  AnetRuntimeNode node;
  int output_data[] = {1, 0};
  node.outputs = IntArrayFromInts(output_data);

  AnetRuntimeTensor* output = micro_context.AllocateTempOutputTensor(&node, 0);
  EXPECT_TRUE(output != nullptr);
  micro_context.DeallocateTempAnetRuntimeTensor(output);

  AnetRuntimeTensor* invalid_output =
      micro_context.AllocateTempOutputTensor(&node, 1);
  EXPECT_TRUE(invalid_output == nullptr);
}

TEST(MicroInterpreterContextTest, TestAllocateTempBuffer) {
  anet_runtime::MicroInterpreterContext micro_context =
      anet_runtime::CreateMicroInterpreterContext();
  micro_context.SetInterpreterState(
      anet_runtime::MicroInterpreterContext::InterpreterState::kPrepare);
  uint8_t* buffer1 =
      micro_context.AllocateTempBuffer(10, anet_runtime::MicroArenaBufferAlignment());
  EXPECT_NE(buffer1, nullptr);
}

TEST(MicroInterpreterContextTest, TestGetTempIntermediateTensor) {
  anet_runtime::MicroInterpreterContext micro_context =
      anet_runtime::CreateMicroInterpreterContext();

  AnetRuntimeNode node;
  int intermediate_data[] = {1, 0};
  node.intermediates = IntArrayFromInts(intermediate_data);

  AnetRuntimeTensor* output = micro_context.AllocateTempIntermediateTensor(&node, 0);
  EXPECT_TRUE(output != nullptr);
  micro_context.DeallocateTempAnetRuntimeTensor(output);

  AnetRuntimeTensor* invalid_output =
      micro_context.AllocateTempIntermediateTensor(&node, 1);
  EXPECT_TRUE(invalid_output == nullptr);
}

TEST(MicroInterpreterContextTest, TestSetDecompressionMemory) {
  anet_runtime::MicroInterpreterContext micro_context =
      anet_runtime::CreateMicroInterpreterContext();

  constexpr size_t kAltMemorySize = 1;
  alignas(16) uint8_t g_alt_memory[kAltMemorySize];
  std::initializer_list<anet_runtime::MicroContext::AlternateMemoryRegion>
      alt_memory_region = {{g_alt_memory, kAltMemorySize}};
  AnetRuntimeStatus status;

  // Test that all of the MicroInterpreterContext fences are correct, by
  // forcing the MicroInterpreterContext state. The SetDecompressionMemory
  // method should only be allowed during the kInit state, and can only be
  // set once.  This is because alternate decompression memory is allocated
  // during the application initiated kPrepare state, and all memory has already
  // been statically allocated during the kInvoke state.

  // fail during Prepare state
  micro_context.SetInterpreterState(
      anet_runtime::MicroInterpreterContext::InterpreterState::kPrepare);
  status = micro_context.SetDecompressionMemory(alt_memory_region.begin(),
                                                alt_memory_region.size());
  EXPECT_EQ(status, kAnetRuntimeError);

  // fail during Invoke state
  micro_context.SetInterpreterState(
      anet_runtime::MicroInterpreterContext::InterpreterState::kInvoke);
  status = micro_context.SetDecompressionMemory(alt_memory_region.begin(),
                                                alt_memory_region.size());
  EXPECT_EQ(status, kAnetRuntimeError);

  // succeed during Init state
  micro_context.SetInterpreterState(
      anet_runtime::MicroInterpreterContext::InterpreterState::kInit);
  status = micro_context.SetDecompressionMemory(alt_memory_region.begin(),
                                                alt_memory_region.size());
  EXPECT_EQ(status, kAnetRuntimeOk);

  // fail on second Init state attempt
  micro_context.SetInterpreterState(
      anet_runtime::MicroInterpreterContext::InterpreterState::kInit);
  status = micro_context.SetDecompressionMemory(alt_memory_region.begin(),
                                                alt_memory_region.size());
  EXPECT_EQ(status, kAnetRuntimeError);
}

TEST(MicroInterpreterContextTest, TestAllocateDecompressionMemory) {
  anet_runtime::MicroInterpreterContext micro_context =
      anet_runtime::CreateMicroInterpreterContext();

  constexpr size_t kAltMemorySize = 30;
  constexpr size_t kAllocateSize = 10;
  alignas(16) uint8_t g_alt_memory[kAltMemorySize];
  std::initializer_list<anet_runtime::MicroContext::AlternateMemoryRegion>
      alt_memory_region = {{g_alt_memory, kAltMemorySize}};

  micro_context.SetInterpreterState(
      anet_runtime::MicroInterpreterContext::InterpreterState::kInit);
  AnetRuntimeStatus status = micro_context.SetDecompressionMemory(
      alt_memory_region.begin(), alt_memory_region.size());
  EXPECT_EQ(status, kAnetRuntimeOk);

  micro_context.SetInterpreterState(
      anet_runtime::MicroInterpreterContext::InterpreterState::kPrepare);

  // allocate first 10 bytes at offset 0 (total allocated is 10 bytes)
  uint8_t* p = static_cast<uint8_t*>(micro_context.AllocateDecompressionMemory(
      kAllocateSize, anet_runtime::MicroArenaBufferAlignment()));
  EXPECT_EQ(p, &g_alt_memory[0]);

  // allocate next 10 bytes at offset 16 (total allocated is 26 bytes)
  p = static_cast<uint8_t*>(micro_context.AllocateDecompressionMemory(
      kAllocateSize, anet_runtime::MicroArenaBufferAlignment()));
  EXPECT_EQ(p, &g_alt_memory[anet_runtime::MicroArenaBufferAlignment()]);

  // fail next allocation of 10 bytes (offset 32 > available memory)
  p = static_cast<uint8_t*>(micro_context.AllocateDecompressionMemory(
      kAllocateSize, anet_runtime::MicroArenaBufferAlignment()));
  EXPECT_EQ(p, nullptr);
}

TEST(MicroInterpreterContextTest, TestResetDecompressionMemory) {
  anet_runtime::MicroInterpreterContext micro_context =
      anet_runtime::CreateMicroInterpreterContext();

  constexpr size_t kAltMemorySize = 30;
  constexpr size_t kAllocateSize = 10;
  alignas(16) uint8_t g_alt_memory[kAltMemorySize];
  std::initializer_list<anet_runtime::MicroContext::AlternateMemoryRegion>
      alt_memory_region = {{g_alt_memory, kAltMemorySize}};

  micro_context.SetInterpreterState(
      anet_runtime::MicroInterpreterContext::InterpreterState::kInit);
  AnetRuntimeStatus status = micro_context.SetDecompressionMemory(
      alt_memory_region.begin(), alt_memory_region.size());
  EXPECT_EQ(status, kAnetRuntimeOk);

  micro_context.SetInterpreterState(
      anet_runtime::MicroInterpreterContext::InterpreterState::kPrepare);

  // allocate first 10 bytes at offset 0 (total allocated is 10 bytes)
  uint8_t* p = static_cast<uint8_t*>(micro_context.AllocateDecompressionMemory(
      kAllocateSize, anet_runtime::MicroArenaBufferAlignment()));
  EXPECT_EQ(p, &g_alt_memory[0]);

  // allocate next 10 bytes at offset 16 (total allocated is 26 bytes)
  p = static_cast<uint8_t*>(micro_context.AllocateDecompressionMemory(
      kAllocateSize, anet_runtime::MicroArenaBufferAlignment()));
  EXPECT_EQ(p, &g_alt_memory[anet_runtime::MicroArenaBufferAlignment()]);

  micro_context.ResetDecompressionMemoryAllocations();

  // allocate first 10 bytes again at offset 0 (total allocated is 10 bytes)
  p = static_cast<uint8_t*>(micro_context.AllocateDecompressionMemory(
      kAllocateSize, anet_runtime::MicroArenaBufferAlignment()));
  EXPECT_EQ(p, &g_alt_memory[0]);
}

TEST(MicroInterpreterContextTest, TestSetCustomDecode) {
  anet_runtime::MicroInterpreterContext micro_context =
      anet_runtime::CreateMicroInterpreterContext();

  const std::initializer_list<anet_runtime::MicroContext::CustomDecodeRegistration>
      cdr = {
          {
              nullptr,  // the test won't instantiate anet_runtime::DecodeState
              anet_runtime::DecodeState::kDcmTypeCustomFirst,
          },
      };
  AnetRuntimeStatus status;

  // Test that all of the MicroInterpreterContext fences are correct, by
  // forcing the MicroInterpreterContext state. The SetCustomDecodeRegistrations
  // method should only be allowed during the kInit state, and can only be
  // set once.

  // fail during Prepare state
  micro_context.SetInterpreterState(
      anet_runtime::MicroInterpreterContext::InterpreterState::kPrepare);
  status = micro_context.SetCustomDecodeRegistrations(cdr.begin(), cdr.size());
  EXPECT_EQ(status, kAnetRuntimeError);

  // fail during Invoke state
  micro_context.SetInterpreterState(
      anet_runtime::MicroInterpreterContext::InterpreterState::kInvoke);
  status = micro_context.SetCustomDecodeRegistrations(cdr.begin(), cdr.size());
  EXPECT_EQ(status, kAnetRuntimeError);

  // succeed during Init state
  micro_context.SetInterpreterState(
      anet_runtime::MicroInterpreterContext::InterpreterState::kInit);
  status = micro_context.SetCustomDecodeRegistrations(cdr.begin(), cdr.size());
  EXPECT_EQ(status, kAnetRuntimeOk);

  // fail on second Init state attempt
  micro_context.SetInterpreterState(
      anet_runtime::MicroInterpreterContext::InterpreterState::kInit);
  status = micro_context.SetCustomDecodeRegistrations(cdr.begin(), cdr.size());
  EXPECT_EQ(status, kAnetRuntimeError);

  // check registered info. matches
  const anet_runtime::MicroContext::CustomDecodeRegistration* registration;
  size_t count;
  std::tie(registration, count) = micro_context.GetCustomDecodeRegistrations();
  EXPECT_EQ(registration, cdr.begin());
  EXPECT_EQ(count, 1U);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
