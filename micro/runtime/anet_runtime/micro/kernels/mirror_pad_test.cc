#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

template <typename T>
void ValidateMirrorPadGoldens(AnetRuntimeTensor* tensors, int tensors_size,
                              const T* golden, T* output, int output_size,
                              AnetRuntimeMirrorPaddingMode mode) {
  AnetRuntimeMirrorPaddingParams builtin_data;
  builtin_data.mode = mode;

  int inputs_array_data[] = {2, 0, 1};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {1, 2};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(outputs_array_data);

  const ANET_MICRO_RUNTIMERegistration registration = Register_MIRROR_PAD();
  micro::KernelRunner runner(registration, tensors, tensors_size, inputs_array,
                             outputs_array, &builtin_data);

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());

  for (int i = 0; i < output_size; ++i) {
    EXPECT_EQ(golden[i], output[i]);
  }
}

template <typename T>
void TestMirrorPad(int* input_shape, const T* input_data, int* pad_shape,
                   const int32_t* pad_data, int* output_shape,
                   const T* golden_data, AnetRuntimeMirrorPaddingMode mode,
                   T* output_data) {
  AnetRuntimeIntArray* input_dims = anet_runtime::testing::IntArrayFromInts(input_shape);
  AnetRuntimeIntArray* pad_dims = anet_runtime::testing::IntArrayFromInts(pad_shape);
  AnetRuntimeIntArray* output_dims = anet_runtime::testing::IntArrayFromInts(output_shape);

  constexpr int inputs_size = 2;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  AnetRuntimeTensor tensors[tensors_size] = {
      anet_runtime::testing::CreateTensor(input_data, input_dims),
      anet_runtime::testing::CreateTensor(pad_data, pad_dims),
      anet_runtime::testing::CreateTensor(output_data, output_dims),
  };

  ValidateMirrorPadGoldens(tensors, tensors_size, golden_data, output_data,
                           anet_runtime::ElementCount(*output_dims), mode);
}

}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(MirrorPadTest, EmptyPad) {
  int input_shape[] = {2, 2, 3};
  int pad_shape[] = {2, 2, 2};
  int output_shape[] = {2, 2, 3};

  const int8_t input_data[] = {1, 2, 3, 4, 5, 6};
  const int32_t pad_data[] = {0, 0, 0, 0};
  int8_t output_data[6];
  const int8_t golden_data[] = {1, 2, 3, 4, 5, 6};

  anet_runtime::testing::TestMirrorPad(input_shape, input_data, pad_shape, pad_data,
                                 output_shape, golden_data,
                                 kAnetRuntimeMirrorPaddingReflect, output_data);
}

TEST(MirrorPadTest, PadOneSide_right_Reflect) {
  int input_shape[] = {2, 2, 3};
  int pad_shape[] = {2, 2, 2};
  int output_shape[] = {2, 3, 4};

  const int8_t input_data[] = {1, 2, 3, 4, 5, 6};
  const int32_t pad_data[] = {0, 1, 0, 1};
  int8_t output_data[12];
  const int8_t golden_data[] = {1, 2, 3, 2, 4, 5, 6, 5, 1, 2, 3, 2};

  anet_runtime::testing::TestMirrorPad(input_shape, input_data, pad_shape, pad_data,
                                 output_shape, golden_data,
                                 kAnetRuntimeMirrorPaddingReflect, output_data);
}

TEST(MirrorPadTest, PadOneSide_left_Reflect) {
  int input_shape[] = {2, 2, 3};
  int pad_shape[] = {2, 2, 2};
  int output_shape[] = {2, 3, 4};

  const int8_t input_data[] = {1, 2, 3, 4, 5, 6};
  const int32_t pad_data[] = {1, 0, 1, 0};
  int8_t output_data[12];
  const int8_t golden_data[] = {5, 4, 5, 6, 2, 1, 2, 3, 5, 4, 5, 6};

  anet_runtime::testing::TestMirrorPad(input_shape, input_data, pad_shape, pad_data,
                                 output_shape, golden_data,
                                 kAnetRuntimeMirrorPaddingReflect, output_data);
}

TEST(MirrorPadTest, PadOneSide_right_Symmetric) {
  int input_shape[] = {2, 2, 3};
  int pad_shape[] = {2, 2, 2};
  int output_shape[] = {2, 3, 4};

  const int8_t input_data[] = {1, 2, 3, 4, 5, 6};
  const int32_t pad_data[] = {0, 1, 0, 1};
  int8_t output_data[12];
  const int8_t golden_data[] = {1, 2, 3, 3, 4, 5, 6, 6, 4, 5, 6, 6};

  anet_runtime::testing::TestMirrorPad(input_shape, input_data, pad_shape, pad_data,
                                 output_shape, golden_data,
                                 kAnetRuntimeMirrorPaddingSymmetric, output_data);
}

TEST(MirrorPadTest, PadOneSide_left_Symmetric) {
  int input_shape[] = {2, 2, 3};
  int pad_shape[] = {2, 2, 2};
  int output_shape[] = {2, 3, 4};

  const int8_t input_data[] = {1, 2, 3, 4, 5, 6};
  const int32_t pad_data[] = {1, 0, 1, 0};
  int8_t output_data[12];
  const int8_t golden_data[] = {1, 1, 2, 3, 1, 1, 2, 3, 4, 4, 5, 6};

  anet_runtime::testing::TestMirrorPad(input_shape, input_data, pad_shape, pad_data,
                                 output_shape, golden_data,
                                 kAnetRuntimeMirrorPaddingSymmetric, output_data);
}
TEST(MirrorPadTest, PadBothSides_Symmetric) {
  int input_shape[] = {2, 2, 3};
  int pad_shape[] = {2, 2, 2};
  int output_shape[] = {2, 4, 5};

  const int8_t input_data[] = {1, 2, 3, 4, 5, 6};
  const int32_t pad_data[] = {1, 1, 1, 1};
  int8_t output_data[20];
  const int8_t golden_data[] = {1, 1, 2, 3, 3, 1, 1, 2, 3, 3,
                                4, 4, 5, 6, 6, 4, 4, 5, 6, 6};

  anet_runtime::testing::TestMirrorPad(input_shape, input_data, pad_shape, pad_data,
                                 output_shape, golden_data,
                                 kAnetRuntimeMirrorPaddingSymmetric, output_data);
}

TEST(MirrorPadTest, PadBothSides_Reflect) {
  int input_shape[] = {2, 2, 3};
  int pad_shape[] = {2, 2, 2};
  int output_shape[] = {2, 4, 5};

  const int8_t input_data[] = {1, 2, 3, 4, 5, 6};
  const int32_t pad_data[] = {1, 1, 1, 1};
  int8_t output_data[20];
  const int8_t golden_data[] = {5, 4, 5, 6, 5, 2, 1, 2, 3, 2,
                                5, 4, 5, 6, 5, 2, 1, 2, 3, 2};

  anet_runtime::testing::TestMirrorPad(input_shape, input_data, pad_shape, pad_data,
                                 output_shape, golden_data,
                                 kAnetRuntimeMirrorPaddingReflect, output_data);
}

TEST(MirrorPadTest, PadBothSides_Symmetric_Whole) {
  int input_shape[] = {2, 2, 3};
  int pad_shape[] = {2, 2, 2};
  int output_shape[] = {2, 6, 9};

  const int8_t input_data[] = {1, 2, 3, 4, 5, 6};
  const int32_t pad_data[] = {2, 2, 3, 3};
  int8_t output_data[54];
  const int8_t golden_data[] = {6, 5, 4, 4, 5, 6, 6, 5, 4, 3, 2, 1, 1, 2,
                                3, 3, 2, 1, 3, 2, 1, 1, 2, 3, 3, 2, 1, 6,
                                5, 4, 4, 5, 6, 6, 5, 4, 6, 5, 4, 4, 5, 6,
                                6, 5, 4, 3, 2, 1, 1, 2, 3, 3, 2, 1};

  anet_runtime::testing::TestMirrorPad(input_shape, input_data, pad_shape, pad_data,
                                 output_shape, golden_data,
                                 kAnetRuntimeMirrorPaddingSymmetric, output_data);
}

TEST(MirrorPadTest, PadBothSides_Reflect_Whole) {
  int input_shape[] = {2, 2, 3};
  int pad_shape[] = {2, 2, 2};
  int output_shape[] = {2, 4, 7};

  const int8_t input_data[] = {1, 2, 3, 4, 5, 6};
  const int32_t pad_data[] = {1, 1, 2, 2};
  int8_t output_data[28];
  const int8_t golden_data[] = {6, 5, 4, 5, 6, 5, 4, 3, 2, 1, 2, 3, 2, 1,
                                6, 5, 4, 5, 6, 5, 4, 3, 2, 1, 2, 3, 2, 1};

  anet_runtime::testing::TestMirrorPad(input_shape, input_data, pad_shape, pad_data,
                                 output_shape, golden_data,
                                 kAnetRuntimeMirrorPaddingReflect, output_data);
}

TEST(MirrorPadTest, Pad_Symmetric) {
  int input_shape[] = {2, 2, 3};
  int pad_shape[] = {2, 2, 2};
  int output_shape[] = {2, 4, 7};

  const int8_t input_data[] = {1, 2, 3, 4, 5, 6};
  const int32_t pad_data[] = {1, 1, 2, 2};
  int8_t output_data[28];
  const int8_t golden_data[] = {2, 1, 1, 2, 3, 3, 2, 2, 1, 1, 2, 3, 3, 2,
                                5, 4, 4, 5, 6, 6, 5, 5, 4, 4, 5, 6, 6, 5};

  anet_runtime::testing::TestMirrorPad(input_shape, input_data, pad_shape, pad_data,
                                 output_shape, golden_data,
                                 kAnetRuntimeMirrorPaddingSymmetric, output_data);
}

TEST(MirrorPadTest, Pad_1D_Reflect) {
  int input_shape[] = {1, 3};
  int pad_shape[] = {2, 1, 2};
  int output_shape[] = {1, 5};

  const int8_t input_data[] = {1, 2, 3, 4, 5, 6};
  const int32_t pad_data[] = {0, 2};
  int8_t output_data[5];
  const int8_t golden_data[] = {1, 2, 3, 2, 1};

  anet_runtime::testing::TestMirrorPad(input_shape, input_data, pad_shape, pad_data,
                                 output_shape, golden_data,
                                 kAnetRuntimeMirrorPaddingReflect, output_data);
}

TEST(MirrorPadTest, Pad_1D_Symmetric) {
  int input_shape[] = {1, 3};
  int pad_shape[] = {2, 1, 2};
  int output_shape[] = {1, 5};

  const int8_t input_data[] = {1, 2, 3, 4, 5, 6};
  const int32_t pad_data[] = {0, 2};
  int8_t output_data[5];
  const int8_t golden_data[] = {1, 2, 3, 3, 2};

  anet_runtime::testing::TestMirrorPad(input_shape, input_data, pad_shape, pad_data,
                                 output_shape, golden_data,
                                 kAnetRuntimeMirrorPaddingSymmetric, output_data);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
