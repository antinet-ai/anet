#include "anet_runtime/micro/memory_helpers.h"

#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

TEST(MemoryHelpersTest, TestAlignPointerUp) {
  uint8_t* input0 = reinterpret_cast<uint8_t*>(0);

  uint8_t* input0_aligned1 = anet_runtime::AlignPointerUp(input0, 1);
  EXPECT_EQ(input0, input0_aligned1);

  uint8_t* input0_aligned2 = anet_runtime::AlignPointerUp(input0, 2);
  EXPECT_EQ(input0, input0_aligned2);

  uint8_t* input0_aligned3 = anet_runtime::AlignPointerUp(input0, 3);
  EXPECT_EQ(input0, input0_aligned3);

  uint8_t* input0_aligned16 = anet_runtime::AlignPointerUp(input0, 16);
  EXPECT_EQ(input0, input0_aligned16);

  uint8_t* input23 = reinterpret_cast<uint8_t*>(23);

  uint8_t* input23_aligned1 = anet_runtime::AlignPointerUp(input23, 1);
  EXPECT_EQ(input23, input23_aligned1);

  uint8_t* input23_aligned2 = anet_runtime::AlignPointerUp(input23, 2);
  uint8_t* expected23_aligned2 = reinterpret_cast<uint8_t*>(24);
  EXPECT_EQ(expected23_aligned2, input23_aligned2);

  uint8_t* input23_aligned3 = anet_runtime::AlignPointerUp(input23, 3);
  uint8_t* expected23_aligned3 = reinterpret_cast<uint8_t*>(24);
  EXPECT_EQ(expected23_aligned3, input23_aligned3);

  uint8_t* input23_aligned16 = anet_runtime::AlignPointerUp(input23, 16);
  uint8_t* expected23_aligned16 = reinterpret_cast<uint8_t*>(32);
  EXPECT_EQ(expected23_aligned16, input23_aligned16);
}

TEST(MemoryHelpersTest, TestAlignPointerDown) {
  uint8_t* input0 = reinterpret_cast<uint8_t*>(0);

  uint8_t* input0_aligned1 = anet_runtime::AlignPointerDown(input0, 1);
  EXPECT_EQ(input0, input0_aligned1);

  uint8_t* input0_aligned2 = anet_runtime::AlignPointerDown(input0, 2);
  EXPECT_EQ(input0, input0_aligned2);

  uint8_t* input0_aligned3 = anet_runtime::AlignPointerDown(input0, 3);
  EXPECT_EQ(input0, input0_aligned3);

  uint8_t* input0_aligned16 = anet_runtime::AlignPointerDown(input0, 16);
  EXPECT_EQ(input0, input0_aligned16);

  uint8_t* input23 = reinterpret_cast<uint8_t*>(23);

  uint8_t* input23_aligned1 = anet_runtime::AlignPointerDown(input23, 1);
  EXPECT_EQ(input23, input23_aligned1);

  uint8_t* input23_aligned2 = anet_runtime::AlignPointerDown(input23, 2);
  uint8_t* expected23_aligned2 = reinterpret_cast<uint8_t*>(22);
  EXPECT_EQ(expected23_aligned2, input23_aligned2);

  uint8_t* input23_aligned3 = anet_runtime::AlignPointerDown(input23, 3);
  uint8_t* expected23_aligned3 = reinterpret_cast<uint8_t*>(21);
  EXPECT_EQ(expected23_aligned3, input23_aligned3);

  uint8_t* input23_aligned16 = anet_runtime::AlignPointerDown(input23, 16);
  uint8_t* expected23_aligned16 = reinterpret_cast<uint8_t*>(16);
  EXPECT_EQ(expected23_aligned16, input23_aligned16);
}

TEST(MemoryHelpersTest, TestAlignSizeUp) {
  EXPECT_EQ(static_cast<size_t>(1), anet_runtime::AlignSizeUp(1, 1));
  EXPECT_EQ(static_cast<size_t>(2), anet_runtime::AlignSizeUp(1, 2));
  EXPECT_EQ(static_cast<size_t>(3), anet_runtime::AlignSizeUp(1, 3));
  EXPECT_EQ(static_cast<size_t>(16), anet_runtime::AlignSizeUp(1, 16));

  EXPECT_EQ(static_cast<size_t>(23), anet_runtime::AlignSizeUp(23, 1));
  EXPECT_EQ(static_cast<size_t>(24), anet_runtime::AlignSizeUp(23, 2));
  EXPECT_EQ(static_cast<size_t>(24), anet_runtime::AlignSizeUp(23, 3));
  EXPECT_EQ(static_cast<size_t>(32), anet_runtime::AlignSizeUp(23, 16));
}

TEST(MemoryHelpersTest, TestTemplatedAlignSizeUp) {
  // Test structure to test AlignSizeUp.
  struct alignas(32) TestAlignSizeUp {
    // Opaque blob
    float blob_data[4];
  };

  EXPECT_EQ(static_cast<size_t>(32), anet_runtime::AlignSizeUp<TestAlignSizeUp>());
  EXPECT_EQ(static_cast<size_t>(64), anet_runtime::AlignSizeUp<TestAlignSizeUp>(2));
}

TEST(MemoryHelpersTest, TestTypeSizeOf) {
  size_t size;
  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::AnetRuntimeTypeSizeOf(kAnetRuntimeFloat16, &size));
  EXPECT_EQ(sizeof(int16_t), size);

  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::AnetRuntimeTypeSizeOf(kAnetRuntimeFloat32, &size));
  EXPECT_EQ(sizeof(float), size);

  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::AnetRuntimeTypeSizeOf(kAnetRuntimeFloat64, &size));
  EXPECT_EQ(sizeof(double), size);

  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::AnetRuntimeTypeSizeOf(kAnetRuntimeInt16, &size));
  EXPECT_EQ(sizeof(int16_t), size);

  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::AnetRuntimeTypeSizeOf(kAnetRuntimeInt32, &size));
  EXPECT_EQ(sizeof(int32_t), size);

  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::AnetRuntimeTypeSizeOf(kAnetRuntimeUInt32, &size));
  EXPECT_EQ(sizeof(uint32_t), size);

  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::AnetRuntimeTypeSizeOf(kAnetRuntimeUInt8, &size));
  EXPECT_EQ(sizeof(uint8_t), size);

  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::AnetRuntimeTypeSizeOf(kAnetRuntimeInt8, &size));
  EXPECT_EQ(sizeof(int8_t), size);

  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::AnetRuntimeTypeSizeOf(kAnetRuntimeInt64, &size));
  EXPECT_EQ(sizeof(int64_t), size);

  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::AnetRuntimeTypeSizeOf(kAnetRuntimeUInt64, &size));
  EXPECT_EQ(sizeof(uint64_t), size);

  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::AnetRuntimeTypeSizeOf(kAnetRuntimeBool, &size));
  EXPECT_EQ(sizeof(bool), size);

  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::AnetRuntimeTypeSizeOf(kAnetRuntimeComplex64, &size));
  EXPECT_EQ(sizeof(float) * 2, size);

  EXPECT_EQ(kAnetRuntimeOk, anet_runtime::AnetRuntimeTypeSizeOf(kAnetRuntimeComplex128, &size));
  EXPECT_EQ(sizeof(double) * 2, size);

  EXPECT_NE(kAnetRuntimeOk, anet_runtime::AnetRuntimeTypeSizeOf(kAnetRuntimeNoType, &size));
}

TEST(MemoryHelpersTest, TestBytesRequiredForTensor) {
  const anet_runtime::Tensor* tensor100 =
      anet_runtime::testing::Create1dFlatbufferTensor(100);
  size_t bytes;
  size_t type_size;
  EXPECT_EQ(kAnetRuntimeOk,
            anet_runtime::BytesRequiredForTensor(*tensor100, &bytes, &type_size));
  EXPECT_EQ(static_cast<size_t>(400), bytes);
  EXPECT_EQ(static_cast<size_t>(4), type_size);

  const anet_runtime::Tensor* tensor200 =
      anet_runtime::testing::Create1dFlatbufferTensor(200);
  EXPECT_EQ(kAnetRuntimeOk,
            anet_runtime::BytesRequiredForTensor(*tensor200, &bytes, &type_size));
  EXPECT_EQ(static_cast<size_t>(800), bytes);
  EXPECT_EQ(static_cast<size_t>(4), type_size);
}
ANET_RUNTIME_MICRO_TESTS_MAIN
