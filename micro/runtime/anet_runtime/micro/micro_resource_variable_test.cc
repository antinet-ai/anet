#include "anet_runtime/micro/micro_resource_variable.h"

#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_context.h"
#include "anet_runtime/micro/micro_utils.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace {

constexpr int kMaxBufferSize = 1024;
uint8_t buffer_[kMaxBufferSize];
int last_allocation_size_;

class MockMicroContext : public MicroContext {
 public:
  void* AllocatePersistentBuffer(size_t size) override {
    last_allocation_size_ = size;
    return buffer_;
  }
  AnetRuntimeStatus RequestScratchBufferInArena(size_t bytes,
                                           int* buffer_idx) override {
    return kAnetRuntimeError;
  }
  void* GetScratchBuffer(int buffer_idx) override { return nullptr; }
  AnetRuntimeTensor* AllocateTempAnetRuntimeTensor(int tensor_idx) override {
    return nullptr;
  }
  void DeallocateTempAnetRuntimeTensor(AnetRuntimeTensor* tensor) override {}
  uint8_t* AllocateTempBuffer(size_t size, size_t alignment) override {
    return nullptr;
  }
  void DeallocateTempBuffer(uint8_t* buffer) override {}
  AnetRuntimeEvalTensor* GetEvalTensor(int tensor_idx) override { return nullptr; }
  AnetRuntimeStatus set_external_context(void* external_context_payload) override {
    return kAnetRuntimeError;
  }
  void* external_context() override { return nullptr; }
  MicroGraph& graph() override { return *graph_; }
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
  bool IsTensorCompressed(const AnetRuntimeNode* node, int tensor_idx) override {
    return false;
  }
  int AllocateDecompressionScratchBuffer(const AnetRuntimeNode* node,
                                         int tensor_idx) override {
    return -1;
  }
  const CompressionTensorData* GetTensorCompressionData(
      const AnetRuntimeNode* node, int tensor_idx) override {
    return nullptr;
  }
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

 private:
  MicroGraph* graph_ = nullptr;
  ANET_RUNTIME_REMOVE_VIRTUAL_DELETE
};

AnetRuntimeContext* GetMockContext() {
  static AnetRuntimeContext mock_context = {};
  static MockMicroContext mock_micro_context;
  mock_micro_context.InitAnetRuntimeContext(&mock_context);
  return &mock_context;
}

}  // namespace
}  // namespace anet_runtime

TEST(MicroResourceVariableTest, CreateVariables) {
  anet_runtime::MicroResourceVariables* resource_variables =
      anet_runtime::MicroResourceVariables::Create(
          anet_runtime::MicroAllocator::Create(anet_runtime::buffer_,
                                         anet_runtime::kMaxBufferSize),
          4);
  int id1 = resource_variables->CreateIdIfNoneFound("", "var1");
  EXPECT_GE(id1, 0);

  int id2 = resource_variables->CreateIdIfNoneFound("", "var2");
  EXPECT_NE(id1, id2);

  int id3 = resource_variables->CreateIdIfNoneFound("foo", "var1");
  EXPECT_NE(id1, id3);
  EXPECT_NE(id2, id3);

  int id4 = resource_variables->CreateIdIfNoneFound("foo", "var2");
  EXPECT_NE(id1, id4);
  EXPECT_NE(id2, id4);
  EXPECT_NE(id3, id4);

  EXPECT_EQ(id2, resource_variables->CreateIdIfNoneFound("", "var2"));
  EXPECT_EQ(id1, resource_variables->CreateIdIfNoneFound("", "var1"));
  EXPECT_EQ(id4, resource_variables->CreateIdIfNoneFound("foo", "var2"));
  EXPECT_EQ(id3, resource_variables->CreateIdIfNoneFound("foo", "var1"));
}

TEST(MicroResourceVariableTest, AllocateResourceBuffers) {
  anet_runtime::MicroResourceVariables* resource_variables =
      anet_runtime::MicroResourceVariables::Create(
          anet_runtime::MicroAllocator::Create(anet_runtime::buffer_,
                                         anet_runtime::kMaxBufferSize),
          2);
  int id1 = resource_variables->CreateIdIfNoneFound("", "var1");
  EXPECT_GE(id1, 0);

  int id2 = resource_variables->CreateIdIfNoneFound("", "var2");
  EXPECT_NE(id1, id2);

  AnetRuntimeTensor tensor = {};
  tensor.bytes = 42;
  resource_variables->Allocate(id1, anet_runtime::GetMockContext(), &tensor);
  EXPECT_EQ(42, anet_runtime::last_allocation_size_);

  tensor.bytes = 100;
  resource_variables->Allocate(id2, anet_runtime::GetMockContext(), &tensor);
  EXPECT_EQ(100, anet_runtime::last_allocation_size_);
}

TEST(MicroResourceVariableTest, VerifyAssignAndReadResourceBuffer) {
  anet_runtime::MicroResourceVariables* resource_variables =
      anet_runtime::MicroResourceVariables::Create(
          anet_runtime::MicroAllocator::Create(anet_runtime::buffer_,
                                         anet_runtime::kMaxBufferSize),
          1);
  int id = resource_variables->CreateIdIfNoneFound("", "var1");
  EXPECT_GE(id, 0);

  AnetRuntimeTensor tensor = {};
  const int bytes = 32 * sizeof(int32_t);
  tensor.bytes = bytes;
  resource_variables->Allocate(id, anet_runtime::GetMockContext(), &tensor);
  EXPECT_EQ(bytes, anet_runtime::last_allocation_size_);

  int32_t golden[32] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                        12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                        23, 24, 25, 26, 27, 28, 29, 30, 31, 32};
  int dims[] = {1, 32};
  AnetRuntimeEvalTensor assign_tensor = {
      {golden},
      anet_runtime::testing::IntArrayFromInts(dims),
      kAnetRuntimeFloat32,
  };
  resource_variables->Assign(
      id, anet_runtime::EvalTensorBytes(&assign_tensor),
      anet_runtime::micro::GetTensorData<void>(&assign_tensor));

  int32_t buffer[32];
  AnetRuntimeEvalTensor read_tensor = {
      {buffer},
      anet_runtime::testing::IntArrayFromInts(dims),
      kAnetRuntimeInt32,
  };
  resource_variables->Read(id, &read_tensor);
  for (int i = 0; i < 32; i++) {
    EXPECT_EQ(buffer[i], golden[i]);
  }
}

TEST(MicroResourceVariableTest, CreateVariablesNullContainer) {
  anet_runtime::MicroResourceVariables* resource_variables =
      anet_runtime::MicroResourceVariables::Create(
          anet_runtime::MicroAllocator::Create(anet_runtime::buffer_,
                                         anet_runtime::kMaxBufferSize),
          4);
  int id1 = resource_variables->CreateIdIfNoneFound(nullptr, "var1");
  EXPECT_GE(id1, 0);

  int id2 = resource_variables->CreateIdIfNoneFound(nullptr, "var2");
  EXPECT_NE(id1, id2);

  EXPECT_EQ(id2, resource_variables->CreateIdIfNoneFound(nullptr, "var2"));
  EXPECT_EQ(id1, resource_variables->CreateIdIfNoneFound(nullptr, "var1"));

  // Null container normalizes to "" (matching Antinet runtime var_handle.cc), and
  // non-null container lookup after a nullptr-container entry must not crash
  // or match the empty-container entry.
  EXPECT_EQ(id1, resource_variables->CreateIdIfNoneFound("", "var1"));
  int id3 = resource_variables->CreateIdIfNoneFound("foo", "var1");
  EXPECT_NE(id1, id3);
  EXPECT_EQ(id1, resource_variables->CreateIdIfNoneFound(nullptr, "var1"));

  // ResetAll before Allocate (resource_buffer == nullptr) must not trigger
  // memset(nullptr, 0, 0) UB.
  EXPECT_EQ(kAnetRuntimeOk, resource_variables->ResetAll());
}

ANET_RUNTIME_MICRO_TESTS_MAIN
