#include <cstdint>
#include <initializer_list>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

constexpr int inputs_size = 2;
constexpr int outputs_size = 1;
constexpr int tensors_size = inputs_size + outputs_size;

void TestComparison(const ANET_MICRO_RUNTIMERegistration& registration, AnetRuntimeTensor* tensors,
                    bool* expected_output_data, bool* output_data,
                    AnetRuntimeStatus expected_invoke_status = kAnetRuntimeOk) {
  const int output_dims_count = ElementCount(*tensors[inputs_size].dims);

  int inputs_array_data[] = {2, 0, 1};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {1, 2};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(outputs_array_data);

  micro::KernelRunner runner(registration, tensors, tensors_size, inputs_array,
                             outputs_array, /*builtin_data=*/nullptr);

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(expected_invoke_status, runner.Invoke());

  if (expected_invoke_status == kAnetRuntimeOk) {
    for (int i = 0; i < output_dims_count; ++i) {
      EXPECT_EQ(expected_output_data[i], output_data[i]);
    }
  }
}

void TestComparisonFloat(const ANET_MICRO_RUNTIMERegistration& registration,
                         int* input1_dims_data, float* input1_data,
                         int* input2_dims_data, float* input2_data,
                         bool* expected_output_data, int* output_dims_data,
                         bool* output_data) {
  AnetRuntimeIntArray* input1_dims = IntArrayFromInts(input1_dims_data);
  AnetRuntimeIntArray* input2_dims = IntArrayFromInts(input2_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);

  AnetRuntimeTensor tensors[tensors_size] = {
      CreateTensor(input1_data, input1_dims),
      CreateTensor(input2_data, input2_dims),
      CreateTensor(output_data, output_dims),
  };

  TestComparison(registration, tensors, expected_output_data, output_data);
}

void TestComparisonBool(const ANET_MICRO_RUNTIMERegistration& registration,
                        int* input1_dims_data, bool* input1_data,
                        int* input2_dims_data, bool* input2_data,
                        bool* expected_output_data, int* output_dims_data,
                        bool* output_data) {
  AnetRuntimeIntArray* input1_dims = IntArrayFromInts(input1_dims_data);
  AnetRuntimeIntArray* input2_dims = IntArrayFromInts(input2_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);

  AnetRuntimeTensor tensors[tensors_size] = {
      CreateTensor(input1_data, input1_dims),
      CreateTensor(input2_data, input2_dims),
      CreateTensor(output_data, output_dims),
  };

  TestComparison(registration, tensors, expected_output_data, output_data);
}

template <typename T>
void TestComparisonInt(const ANET_MICRO_RUNTIMERegistration& registration,
                       int* input1_dims_data, T* input1_data,
                       int* input2_dims_data, T* input2_data,
                       bool* expected_output_data, int* output_dims_data,
                       bool* output_data) {
  AnetRuntimeIntArray* input1_dims = IntArrayFromInts(input1_dims_data);
  AnetRuntimeIntArray* input2_dims = IntArrayFromInts(input2_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);

  AnetRuntimeTensor tensors[tensors_size] = {
      CreateTensor(input1_data, input1_dims),
      CreateTensor(input2_data, input2_dims),
      CreateTensor(output_data, output_dims),
  };

  TestComparison(registration, tensors, expected_output_data, output_data);
}

void TestComparisonQuantizedInt8(const ANET_MICRO_RUNTIMERegistration& registration,
                                 int* input1_dims_data, float* input1_data,
                                 int8_t* input1_quantized, float input1_scale,
                                 int input1_zero_point, int* input2_dims_data,
                                 float* input2_data, int8_t* input2_quantized,
                                 float input2_scale, int input2_zero_point,
                                 bool* expected_output_data,
                                 int* output_dims_data, bool* output_data) {
  AnetRuntimeIntArray* input1_dims = IntArrayFromInts(input1_dims_data);
  AnetRuntimeIntArray* input2_dims = IntArrayFromInts(input2_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);

  AnetRuntimeTensor tensors[tensors_size] = {
      CreateQuantizedTensor(input1_data, input1_quantized, input1_dims,
                            input1_scale, input1_zero_point),
      CreateQuantizedTensor(input2_data, input2_quantized, input2_dims,
                            input2_scale, input2_zero_point),
      CreateTensor(output_data, output_dims),
  };

  TestComparison(registration, tensors, expected_output_data, output_data);
}

void TestComparisonQuantizedInt16(
    const ANET_MICRO_RUNTIMERegistration& registration, int* input1_dims_data,
    float* input1_data, int16_t* input1_quantized, float input1_scale,
    int input1_zero_point, int* input2_dims_data, float* input2_data,
    int16_t* input2_quantized, float input2_scale, int input2_zero_point,
    bool* expected_output_data, int* output_dims_data, bool* output_data,
    AnetRuntimeStatus expected_invoke_status = kAnetRuntimeOk) {
  AnetRuntimeIntArray* input1_dims = IntArrayFromInts(input1_dims_data);
  AnetRuntimeIntArray* input2_dims = IntArrayFromInts(input2_dims_data);
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);

  AnetRuntimeTensor tensors[tensors_size] = {
      CreateQuantizedTensor(input1_data, input1_quantized, input1_dims,
                            input1_scale, input1_zero_point),
      CreateQuantizedTensor(input2_data, input2_quantized, input2_dims,
                            input2_scale, input2_zero_point),
      CreateTensor(output_data, output_dims),
  };

  TestComparison(registration, tensors, expected_output_data, output_data,
                 expected_invoke_status);
}

void TestQuantizedInt8NoBroadcast20Elements(
    const ANET_MICRO_RUNTIMERegistration& registration, bool* expected_output) {
  // 20 elements ({1, 2, 5, 2}) exercises both 16-wide SIMD and 4-element
  // remainder paths on vectorized backends.
  int dims[] = {4, 1, 2, 5, 2};
  float input1_data[] = {1,   -9, 7,  3, 0,  -15, 12, -4, 5, 20,
                         -20, 8,  -1, 0, 14, -7,  2,  -3, 6, 10};
  float input2_data[] = {-1,  2, 7,  5, 0,  -10, 12, -6, 8, 15,
                         -20, 9, -1, 1, 10, -7,  4,  -5, 6, 9};

  const float input1_scale = 0.5f;
  const int input1_zero_point = -5;
  const float input2_scale = 0.25f;
  const int input2_zero_point = 5;
  int8_t input1_quantized[20];
  int8_t input2_quantized[20];
  bool output_data[20];

  TestComparisonQuantizedInt8(
      registration, dims, input1_data, input1_quantized, input1_scale,
      input1_zero_point, dims, input2_data, input2_quantized, input2_scale,
      input2_zero_point, expected_output, dims, output_data);
}

}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(ComparisonsTest, EqualBool) {
  int input1_dim[] = {4, 1, 1, 1, 4};
  int input2_dim[] = {4, 1, 1, 1, 4};

  bool input1_data[] = {true, false, true, false};
  bool input2_data[] = {true, true, false, false};

  bool expected_data[] = {true, false, false, true};
  int expected_dim[] = {4, 1, 1, 1, 4};

  bool output_data[4];
  anet_runtime::testing::TestComparisonBool(anet_runtime::Register_EQUAL(), input1_dim,
                                      input1_data, input2_dim, input2_data,
                                      expected_data, expected_dim, output_data);
}

TEST(ComparisonsTest, EqualFloat) {
  int input1_dim[] = {4, 1, 1, 1, 4};
  int input2_dim[] = {4, 1, 1, 1, 4};

  float input1_data[] = {0.1, 0.9, 0.7, 0.3};
  float input2_data[] = {0.1, 0.2, 0.6, 0.5};

  bool expected_data[] = {true, false, false, false};
  int expected_dim[] = {4, 1, 1, 1, 4};

  bool output_data[4];
  anet_runtime::testing::TestComparisonFloat(
      anet_runtime::Register_EQUAL(), input1_dim, input1_data, input2_dim,
      input2_data, expected_data, expected_dim, output_data);
}

TEST(ComparisonsTest, EqualInt) {
  int input1_dim[] = {4, 1, 1, 1, 4};
  int input2_dim[] = {4, 1, 1, 1, 4};

  int32_t input1_data[] = {-1, 9, 7, 3};
  int32_t input2_data[] = {1, 2, 7, 5};

  bool expected_data[] = {false, false, true, false};
  int expected_dim[] = {4, 1, 1, 1, 4};
  bool output_data[4];
  anet_runtime::testing::TestComparisonInt(anet_runtime::Register_EQUAL(), input1_dim,
                                     input1_data, input2_dim, input2_data,
                                     expected_data, expected_dim, output_data);
}

TEST(ComparisonsTest, EqualBroadcast) {
  int input1_dim[] = {4, 1, 1, 1, 4};
  int input2_dim[] = {4, 1, 1, 1, 1};

  int32_t input1_data[] = {-1, 9, 7, 3};
  int32_t input2_data[] = {7};

  bool expected_data[] = {false, false, true, false};
  int expected_dim[] = {4, 1, 1, 1, 4};

  bool output_data[4];
  anet_runtime::testing::TestComparisonInt(anet_runtime::Register_EQUAL(), input1_dim,
                                     input1_data, input2_dim, input2_data,
                                     expected_data, expected_dim, output_data);
}

TEST(ComparisonsTest, EqualBroadcastTwoD) {
  int input1_dim[] = {4, 1, 1, 2, 4};
  int input2_dim[] = {4, 1, 1, 1, 4};

  int32_t input1_data[] = {-1, 9, 7, 3, 2, 4, 2, 8};
  int32_t input2_data[] = {7, 1, 2, 4};

  bool expected_data[] = {false, false, false, false,
                          false, false, true,  false};
  int expected_dim[] = {4, 1, 1, 2, 4};

  bool output_data[8];
  anet_runtime::testing::TestComparisonInt(anet_runtime::Register_EQUAL(), input1_dim,
                                     input1_data, input2_dim, input2_data,
                                     expected_data, expected_dim, output_data);
}

TEST(ComparisonsTest, NotEqualBool) {
  int input1_dim[] = {4, 1, 1, 1, 4};
  int input2_dim[] = {4, 1, 1, 1, 4};

  bool input1_data[] = {true, false, true, false};
  bool input2_data[] = {true, true, false, false};

  bool expected_data[] = {false, true, true, false};
  int expected_dim[] = {4, 1, 1, 1, 4};

  bool output_data[4];
  anet_runtime::testing::TestComparisonBool(anet_runtime::Register_NOT_EQUAL(), input1_dim,
                                      input1_data, input2_dim, input2_data,
                                      expected_data, expected_dim, output_data);
}

TEST(ComparisonsTest, NotEqualFloat) {
  int input1_dim[] = {4, 1, 1, 1, 4};
  int input2_dim[] = {4, 1, 1, 1, 4};

  float input1_data[] = {0.1, 0.9, 0.7, 0.3};
  float input2_data[] = {0.1, 0.2, 0.6, 0.5};

  bool expected_data[] = {false, true, true, true};
  int expected_dim[] = {4, 1, 1, 1, 4};

  bool output_data[4];
  anet_runtime::testing::TestComparisonFloat(
      anet_runtime::Register_NOT_EQUAL(), input1_dim, input1_data, input2_dim,
      input2_data, expected_data, expected_dim, output_data);
}

TEST(ComparisonsTest, NotEqualInt) {
  int input1_dim[] = {4, 1, 1, 1, 4};
  int input2_dim[] = {4, 1, 1, 1, 4};

  int32_t input1_data[] = {-1, 9, 7, 3};
  int32_t input2_data[] = {1, 2, 7, 5};

  bool expected_data[] = {true, true, false, true};
  int expected_dim[] = {4, 1, 1, 1, 4};

  bool output_data[4];
  anet_runtime::testing::TestComparisonInt(anet_runtime::Register_NOT_EQUAL(), input1_dim,
                                     input1_data, input2_dim, input2_data,
                                     expected_data, expected_dim, output_data);
}

TEST(ComparisonsTest, NotEqualBroadcast) {
  int input1_dim[] = {4, 1, 1, 1, 4};
  int input2_dim[] = {4, 1, 1, 1, 1};

  int32_t input1_data[] = {-1, 9, 7, 3};
  int32_t input2_data[] = {7};

  bool expected_data[] = {true, true, false, true};
  int expected_dim[] = {4, 1, 1, 1, 4};

  bool output_data[4];
  anet_runtime::testing::TestComparisonInt(anet_runtime::Register_NOT_EQUAL(), input1_dim,
                                     input1_data, input2_dim, input2_data,
                                     expected_data, expected_dim, output_data);
}

TEST(ComparisonsTest, NotEqualBroadcastTwoD) {
  int input1_dim[] = {4, 1, 1, 2, 4};
  int input2_dim[] = {4, 1, 1, 1, 4};

  int32_t input1_data[] = {-1, 9, 7, 3, 2, 4, 2, 8};
  int32_t input2_data[] = {7, 1, 2, 4};

  bool expected_data[] = {true, true, true, true, true, true, false, true};
  int expected_dim[] = {4, 1, 1, 2, 4};

  bool output_data[8];
  anet_runtime::testing::TestComparisonInt(anet_runtime::Register_NOT_EQUAL(), input1_dim,
                                     input1_data, input2_dim, input2_data,
                                     expected_data, expected_dim, output_data);
}

TEST(ComparisonsTest, GreaterFloat) {
  int input1_dim[] = {4, 1, 1, 1, 4};
  int input2_dim[] = {4, 1, 1, 1, 4};

  float input1_data[] = {0.1, 0.9, 0.7, 0.3};
  float input2_data[] = {0.1, 0.2, 0.6, 0.5};

  bool expected_data[] = {false, true, true, false};
  int expected_dim[] = {4, 1, 1, 1, 4};

  bool output_data[4];
  anet_runtime::testing::TestComparisonFloat(
      anet_runtime::Register_GREATER(), input1_dim, input1_data, input2_dim,
      input2_data, expected_data, expected_dim, output_data);
}

TEST(ComparisonsTest, GreaterInt) {
  int input1_dim[] = {4, 1, 1, 1, 4};
  int input2_dim[] = {4, 1, 1, 1, 4};

  int32_t input1_data[] = {-1, 9, 7, 3};
  int32_t input2_data[] = {1, 2, 7, 5};

  bool expected_data[] = {false, true, false, false};
  int expected_dim[] = {4, 1, 1, 1, 4};

  bool output_data[4];
  anet_runtime::testing::TestComparisonInt(anet_runtime::Register_GREATER(), input1_dim,
                                     input1_data, input2_dim, input2_data,
                                     expected_data, expected_dim, output_data);
}

TEST(ComparisonsTest, GreaterBroadcast) {
  int input1_dim[] = {4, 1, 1, 1, 4};
  int input2_dim[] = {4, 1, 1, 1, 1};

  int32_t input1_data[] = {-1, 9, 7, 3};
  int32_t input2_data[] = {7};

  bool expected_data[] = {false, true, false, false};
  int expected_dim[] = {4, 1, 1, 1, 4};

  bool output_data[4];
  anet_runtime::testing::TestComparisonInt(anet_runtime::Register_GREATER(), input1_dim,
                                     input1_data, input2_dim, input2_data,
                                     expected_data, expected_dim, output_data);
}

TEST(ComparisonsTest, GreaterBroadcastTwoD) {
  int input1_dim[] = {4, 1, 1, 2, 4};
  int input2_dim[] = {4, 1, 1, 1, 4};

  int32_t input1_data[] = {-1, 9, 7, 3, 2, 4, 2, 8};
  int32_t input2_data[] = {7, 1, 2, 4};

  bool expected_data[] = {false, true, true, false, false, true, false, true};
  int expected_dim[] = {4, 1, 1, 2, 4};

  bool output_data[8];
  anet_runtime::testing::TestComparisonInt(anet_runtime::Register_GREATER(), input1_dim,
                                     input1_data, input2_dim, input2_data,
                                     expected_data, expected_dim, output_data);
}

TEST(ComparisonsTest, GreaterEqualFloat) {
  int input1_dim[] = {4, 1, 1, 1, 4};
  int input2_dim[] = {4, 1, 1, 1, 4};

  float input1_data[] = {0.1, 0.9, 0.7, 0.3};
  float input2_data[] = {0.1, 0.2, 0.6, 0.5};

  bool expected_data[] = {true, true, true, false};
  int expected_dim[] = {4, 1, 1, 1, 4};

  bool output_data[4];
  anet_runtime::testing::TestComparisonFloat(
      anet_runtime::Register_GREATER_EQUAL(), input1_dim, input1_data, input2_dim,
      input2_data, expected_data, expected_dim, output_data);
}

TEST(ComparisonsTest, GreaterEqualInt) {
  int input1_dim[] = {4, 1, 1, 1, 4};
  int input2_dim[] = {4, 1, 1, 1, 4};

  int32_t input1_data[] = {-1, 9, 7, 3};
  int32_t input2_data[] = {1, 2, 7, 5};

  bool expected_data[] = {false, true, true, false};
  int expected_dim[] = {4, 1, 1, 1, 4};

  bool output_data[4];
  anet_runtime::testing::TestComparisonInt(
      anet_runtime::Register_GREATER_EQUAL(), input1_dim, input1_data, input2_dim,
      input2_data, expected_data, expected_dim, output_data);
}

TEST(ComparisonsTest, GreaterEqualBroadcast) {
  int input1_dim[] = {4, 1, 1, 1, 4};
  int input2_dim[] = {4, 1, 1, 1, 1};

  int32_t input1_data[] = {-1, 9, 7, 3};
  int32_t input2_data[] = {7};

  bool expected_data[] = {false, true, true, false};
  int expected_dim[] = {4, 1, 1, 1, 4};

  bool output_data[4];
  anet_runtime::testing::TestComparisonInt(
      anet_runtime::Register_GREATER_EQUAL(), input1_dim, input1_data, input2_dim,
      input2_data, expected_data, expected_dim, output_data);
}

TEST(ComparisonsTest, GreaterEqualBroadcastTwoD) {
  int input1_dim[] = {4, 1, 1, 2, 4};
  int input2_dim[] = {4, 1, 1, 1, 4};

  int32_t input1_data[] = {-1, 9, 7, 3, 2, 4, 2, 8};
  int32_t input2_data[] = {7, 1, 2, 4};

  bool expected_data[] = {false, true, true, false, false, true, true, true};
  int expected_dim[] = {4, 1, 1, 2, 4};

  bool output_data[8];
  anet_runtime::testing::TestComparisonInt(
      anet_runtime::Register_GREATER_EQUAL(), input1_dim, input1_data, input2_dim,
      input2_data, expected_data, expected_dim, output_data);
}

TEST(ComparisonsTest, LessFloat) {
  int input1_dim[] = {4, 1, 1, 1, 4};
  int input2_dim[] = {4, 1, 1, 1, 4};

  float input1_data[] = {0.1, 0.9, 0.7, 0.3};
  float input2_data[] = {0.1, 0.2, 0.6, 0.5};

  bool expected_data[] = {false, false, false, true};
  int expected_dim[] = {4, 1, 1, 1, 4};

  bool output_data[4];
  anet_runtime::testing::TestComparisonFloat(
      anet_runtime::Register_LESS(), input1_dim, input1_data, input2_dim, input2_data,
      expected_data, expected_dim, output_data);
}

TEST(ComparisonsTest, LessInt) {
  int input1_dim[] = {4, 1, 1, 1, 4};
  int input2_dim[] = {4, 1, 1, 1, 4};

  int32_t input1_data[] = {-1, 9, 7, 3};
  int32_t input2_data[] = {1, 2, 6, 5};

  bool expected_data[] = {true, false, false, true};
  int expected_dim[] = {4, 1, 1, 1, 4};

  bool output_data[4];
  anet_runtime::testing::TestComparisonInt(anet_runtime::Register_LESS(), input1_dim,
                                     input1_data, input2_dim, input2_data,
                                     expected_data, expected_dim, output_data);
}

TEST(ComparisonsTest, LessBroadcast) {
  int input1_dim[] = {4, 1, 1, 1, 4};
  int input2_dim[] = {4, 1, 1, 1, 1};

  int32_t input1_data[] = {-1, 9, 7, 3};
  int32_t input2_data[] = {7};

  bool expected_data[] = {true, false, false, true};
  int expected_dim[] = {4, 1, 1, 1, 4};

  bool output_data[4];
  anet_runtime::testing::TestComparisonInt(anet_runtime::Register_LESS(), input1_dim,
                                     input1_data, input2_dim, input2_data,
                                     expected_data, expected_dim, output_data);
}

TEST(ComparisonsTest, LessBroadcastTwoD) {
  int input1_dim[] = {4, 1, 1, 2, 4};
  int input2_dim[] = {4, 1, 1, 1, 4};

  int32_t input1_data[] = {-1, 9, 7, 3, 2, 4, 6, 8};
  int32_t input2_data[] = {7, 1, 2, 4};

  bool expected_data[] = {true, false, false, true, true, false, false, false};
  int expected_dim[] = {4, 1, 1, 2, 4};

  bool output_data[8];
  anet_runtime::testing::TestComparisonInt(anet_runtime::Register_LESS(), input1_dim,
                                     input1_data, input2_dim, input2_data,
                                     expected_data, expected_dim, output_data);
}

TEST(ComparisonsTest, LessEqualFloat) {
  int input1_dim[] = {4, 1, 1, 1, 4};
  int input2_dim[] = {4, 1, 1, 1, 4};

  float input1_data[] = {0.1, 0.9, 0.7, 0.3};
  float input2_data[] = {0.1, 0.2, 0.6, 0.5};

  bool expected_data[] = {true, false, false, true};
  int expected_dim[] = {4, 1, 1, 1, 4};

  bool output_data[4];
  anet_runtime::testing::TestComparisonFloat(
      anet_runtime::Register_LESS_EQUAL(), input1_dim, input1_data, input2_dim,
      input2_data, expected_data, expected_dim, output_data);
}

TEST(ComparisonsTest, LessEqualInt) {
  int input1_dim[] = {4, 1, 1, 1, 4};
  int input2_dim[] = {4, 1, 1, 1, 4};

  int32_t input1_data[] = {-1, 9, 7, 3};
  int32_t input2_data[] = {1, 2, 7, 5};

  bool expected_data[] = {true, false, true, true};
  int expected_dim[] = {4, 1, 1, 1, 4};

  bool output_data[4];
  anet_runtime::testing::TestComparisonInt(anet_runtime::Register_LESS_EQUAL(), input1_dim,
                                     input1_data, input2_dim, input2_data,
                                     expected_data, expected_dim, output_data);
}

TEST(ComparisonsTest, LessEqualBroadcast) {
  int input1_dim[] = {4, 1, 1, 1, 4};
  int input2_dim[] = {4, 1, 1, 1, 1};

  int32_t input1_data[] = {-1, 9, 7, 3};
  int32_t input2_data[] = {7};

  bool expected_data[] = {true, false, true, true};
  int expected_dim[] = {4, 1, 1, 1, 4};

  bool output_data[4];
  anet_runtime::testing::TestComparisonInt(anet_runtime::Register_LESS_EQUAL(), input1_dim,
                                     input1_data, input2_dim, input2_data,
                                     expected_data, expected_dim, output_data);
}

TEST(ComparisonsTest, LessEqualBroadcastTwoD) {
  int input1_dim[] = {4, 1, 1, 2, 4};
  int input2_dim[] = {4, 1, 1, 1, 4};

  int32_t input1_data[] = {-1, 9, 7, 3, 2, 4, 2, 8};
  int32_t input2_data[] = {7, 1, 2, 4};

  bool expected_data[] = {true, false, false, true, true, false, true, false};
  int expected_dim[] = {4, 1, 1, 2, 4};

  bool output_data[8];
  anet_runtime::testing::TestComparisonInt(anet_runtime::Register_LESS_EQUAL(), input1_dim,
                                     input1_data, input2_dim, input2_data,
                                     expected_data, expected_dim, output_data);
}

TEST(ComparisonsTest, EqualQuantizedInt8) {
  int input1_dim[] = {4, 1, 2, 2, 1};
  int input2_dim[] = {4, 1, 2, 2, 1};

  float input1_data[] = {1, -9, 7, 3};
  float input2_data[] = {-1, 2, 7, 5};

  bool expected_data[] = {false, false, true, false};
  int expected_dim[] = {4, 1, 2, 2, 1};

  const float input1_scale = 0.5;
  const int input1_zero_point = -5;
  const float input2_scale = 0.25;
  const int input2_zero_point = 5;
  int8_t input1_quantized[4];
  int8_t input2_quantized[4];

  bool output_data[4];
  anet_runtime::testing::TestComparisonQuantizedInt8(
      anet_runtime::Register_EQUAL(), input1_dim, input1_data, input1_quantized,
      input1_scale, input1_zero_point, input2_dim, input2_data,
      input2_quantized, input2_scale, input2_zero_point, expected_data,
      expected_dim, output_data);
}

TEST(ComparisonsTest, NotEqualQuantizedInt8) {
  int input1_dim[] = {4, 1, 2, 2, 1};
  int input2_dim[] = {4, 1, 2, 2, 1};

  float input1_data[] = {1, -9, 7, 3};
  float input2_data[] = {1, 2, 7, 5};

  bool expected_data[] = {false, true, false, true};
  int expected_dim[] = {4, 1, 2, 2, 1};

  const float input1_scale = 0.5;
  const int input1_zero_point = -5;
  const float input2_scale = 0.25;
  const int input2_zero_point = 5;
  int8_t input1_quantized[4];
  int8_t input2_quantized[4];

  bool output_data[4];
  anet_runtime::testing::TestComparisonQuantizedInt8(
      anet_runtime::Register_NOT_EQUAL(), input1_dim, input1_data, input1_quantized,
      input1_scale, input1_zero_point, input2_dim, input2_data,
      input2_quantized, input2_scale, input2_zero_point, expected_data,
      expected_dim, output_data);
}

TEST(ComparisonsTest, NotEqualQuantizedInt8WithBroadcast) {
  const int num_shapes = 4;
  const int max_shape_size = 5;
  int test_shapes[num_shapes][max_shape_size] = {
      {1, 6}, {2, 2, 3}, {3, 2, 1, 3}, {4, 1, 3, 1, 2}};

  for (int i = 0; i < num_shapes; ++i) {
    int* input1_dim = test_shapes[i];
    int input2_dim[] = {1, 1};
    float input1_data[] = {20, -2, -71, 8, 11, 20};
    float input2_data[] = {8};

    bool expected_data[] = {true, true, true, false, true, true};
    int* expected_dim = input1_dim;

    const float input1_scale = 0.5;
    const int input1_zero_point = -9;
    int8_t input1_quantized[6];
    int8_t input2_quantized[6];

    bool output_data[6];
    anet_runtime::testing::TestComparisonQuantizedInt8(
        anet_runtime::Register_NOT_EQUAL(), input1_dim, input1_data, input1_quantized,
        input1_scale, input1_zero_point, input2_dim, input2_data,
        input2_quantized, input1_scale, input1_zero_point, expected_data,
        expected_dim, output_data);
  }
}

TEST(ComparisonsTest, GreaterQuantizedInt8WithBroadcast) {
  const int num_shapes = 4;
  const int max_shape_size = 5;
  int test_shapes[num_shapes][max_shape_size] = {
      {1, 6}, {2, 2, 3}, {3, 2, 1, 3}, {4, 1, 3, 1, 2}};

  for (int i = 0; i < num_shapes; ++i) {
    int* input1_dim = test_shapes[i];
    int input2_dim[] = {1, 1};
    float input1_data[] = {20, -2, -71, 8, 11, 20};
    float input2_data[] = {8};

    bool expected_data[] = {true, false, false, false, true, true};
    int* expected_dim = input1_dim;

    const float input1_scale = 0.5;
    const int input1_zero_point = -9;
    int8_t input1_quantized[6];
    int8_t input2_quantized[6];

    bool output_data[6];
    anet_runtime::testing::TestComparisonQuantizedInt8(
        anet_runtime::Register_GREATER(), input1_dim, input1_data, input1_quantized,
        input1_scale, input1_zero_point, input2_dim, input2_data,
        input2_quantized, input1_scale, input1_zero_point, expected_data,
        expected_dim, output_data);
  }
}

TEST(ComparisonsTest, GreaterInt16WithBroadcast) {
  const int num_shapes = 4;
  const int max_shape_size = 5;
  int test_shapes[num_shapes][max_shape_size] = {
      {1, 6}, {2, 2, 3}, {3, 2, 1, 3}, {4, 1, 3, 1, 2}};

  for (int i = 0; i < num_shapes; ++i) {
    int* input1_dim = test_shapes[i];
    int input2_dim[] = {1, 1};
    int16_t input1_data[] = {20, -2, -71, 8, 11, 20};
    int16_t input2_data[] = {8};

    bool expected_data[] = {true, false, false, false, true, true};
    int* expected_dim = input1_dim;

    bool output_data[6];
    anet_runtime::testing::TestComparisonInt(
        anet_runtime::Register_GREATER(), input1_dim, input1_data, input2_dim,
        input2_data, expected_data, expected_dim, output_data);
  }
}

TEST(ComparisonsTest, GreaterQuantizedInt16Unsupported) {
  int input1_dim[] = {2, 2, 3};
  int input2_dim[] = {1, 1};
  float input1_data[] = {20, -2, -71, 8, 11, 20};
  float input2_data[] = {8};
  bool expected_data[] = {true, false, false, false, true, true};

  const float input_scale = 0.5f;
  const int input_zero_point = 0;
  int16_t input1_quantized[6];
  int16_t input2_quantized[1];
  bool output_data[6];

  anet_runtime::testing::TestComparisonQuantizedInt16(
      anet_runtime::Register_GREATER(), input1_dim, input1_data, input1_quantized,
      input_scale, input_zero_point, input2_dim, input2_data, input2_quantized,
      input_scale, input_zero_point, expected_data, input1_dim, output_data,
      kAnetRuntimeError);
}

TEST(ComparisonsTest, GreaterEqualQuantizedInt8WithBroadcast) {
  const int num_shapes = 4;
  const int max_shape_size = 5;
  int test_shapes[num_shapes][max_shape_size] = {
      {1, 6}, {2, 2, 3}, {3, 2, 1, 3}, {4, 1, 3, 1, 2}};

  for (int i = 0; i < num_shapes; ++i) {
    int* input1_dim = test_shapes[i];
    int input2_dim[] = {1, 1};
    float input1_data[] = {20, -2, -71, 8, 11, 20};
    float input2_data[] = {8};

    bool expected_data[] = {true, false, false, true, true, true};
    int* expected_dim = input1_dim;

    const float input1_scale = 0.5;
    const int input1_zero_point = -9;
    int8_t input1_quantized[6];
    int8_t input2_quantized[6];

    bool output_data[6];
    anet_runtime::testing::TestComparisonQuantizedInt8(
        anet_runtime::Register_GREATER_EQUAL(), input1_dim, input1_data,
        input1_quantized, input1_scale, input1_zero_point, input2_dim,
        input2_data, input2_quantized, input1_scale, input1_zero_point,
        expected_data, expected_dim, output_data);
  }
}

TEST(ComparisonsTest, LessQuantizedInt8WithBroadcast) {
  const int num_shapes = 4;
  const int max_shape_size = 5;
  int test_shapes[num_shapes][max_shape_size] = {
      {1, 6}, {2, 2, 3}, {3, 2, 1, 3}, {4, 1, 3, 1, 2}};

  for (int i = 0; i < num_shapes; ++i) {
    int* input1_dim = test_shapes[i];
    int input2_dim[] = {1, 1};
    float input1_data[] = {20, -2, -71, 8, 11, 20};
    float input2_data[] = {8};

    bool expected_data[] = {false, true, true, false, false, false};
    int* expected_dim = input1_dim;

    const float input1_scale = 0.5;
    const int input1_zero_point = -9;
    int8_t input1_quantized[6];
    int8_t input2_quantized[6];

    bool output_data[6];
    anet_runtime::testing::TestComparisonQuantizedInt8(
        anet_runtime::Register_LESS(), input1_dim, input1_data, input1_quantized,
        input1_scale, input1_zero_point, input2_dim, input2_data,
        input2_quantized, input1_scale, input1_zero_point, expected_data,
        expected_dim, output_data);
  }
}

TEST(ComparisonsTest, LessEqualQuantizedInt8WithBroadcast) {
  const int num_shapes = 4;
  const int max_shape_size = 5;
  int test_shapes[num_shapes][max_shape_size] = {
      {1, 6}, {2, 2, 3}, {3, 2, 1, 3}, {4, 1, 3, 1, 2}};

  for (int i = 0; i < num_shapes; ++i) {
    int* input1_dim = test_shapes[i];
    int input2_dim[] = {1, 1};
    float input1_data[] = {20, -2, -71, 8, 11, 20};
    float input2_data[] = {8};

    bool expected_data[] = {false, true, true, true, false, false};
    int* expected_dim = input1_dim;

    const float input1_scale = 0.5;
    const int input1_zero_point = -9;
    int8_t input1_quantized[6];
    int8_t input2_quantized[6];

    bool output_data[6];
    anet_runtime::testing::TestComparisonQuantizedInt8(
        anet_runtime::Register_LESS_EQUAL(), input1_dim, input1_data,
        input1_quantized, input1_scale, input1_zero_point, input2_dim,
        input2_data, input2_quantized, input1_scale, input1_zero_point,
        expected_data, expected_dim, output_data);
  }
}

TEST(ComparisonsTest, EqualQuantizedInt8NoBroadcast) {
  bool expected[] = {false, false, true,  false, true,  false, true,
                     false, false, false, true,  false, true,  false,
                     false, true,  false, false, true,  false};
  anet_runtime::testing::TestQuantizedInt8NoBroadcast20Elements(
      anet_runtime::Register_EQUAL(), expected);
}

TEST(ComparisonsTest, NotEqualQuantizedInt8NoBroadcast) {
  bool expected[] = {true, true,  false, true,  false, true,  false,
                     true, true,  true,  false, true,  false, true,
                     true, false, true,  true,  false, true};
  anet_runtime::testing::TestQuantizedInt8NoBroadcast20Elements(
      anet_runtime::Register_NOT_EQUAL(), expected);
}

TEST(ComparisonsTest, GreaterQuantizedInt8NoBroadcast) {
  bool expected[] = {true, false, false, false, false, false, false,
                     true, false, true,  false, false, false, false,
                     true, false, false, true,  false, true};
  anet_runtime::testing::TestQuantizedInt8NoBroadcast20Elements(
      anet_runtime::Register_GREATER(), expected);
}

TEST(ComparisonsTest, GreaterEqualQuantizedInt8NoBroadcast) {
  bool expected[] = {true, false, true,  false, true,  false, true,
                     true, false, true,  true,  false, true,  false,
                     true, true,  false, true,  true,  true};
  anet_runtime::testing::TestQuantizedInt8NoBroadcast20Elements(
      anet_runtime::Register_GREATER_EQUAL(), expected);
}

TEST(ComparisonsTest, LessQuantizedInt8NoBroadcast) {
  bool expected[] = {false, true,  false, true,  false, true,  false,
                     false, true,  false, false, true,  false, true,
                     false, false, true,  false, false, false};
  anet_runtime::testing::TestQuantizedInt8NoBroadcast20Elements(
      anet_runtime::Register_LESS(), expected);
}

TEST(ComparisonsTest, LessEqualQuantizedInt8NoBroadcast) {
  bool expected[] = {false, true, true,  true,  true, true, true,
                     false, true, false, true,  true, true, true,
                     false, true, true,  false, true, false};
  anet_runtime::testing::TestQuantizedInt8NoBroadcast20Elements(
      anet_runtime::Register_LESS_EQUAL(), expected);
}

TEST(ComparisonsTest, EqualInt16) {
  int dims[] = {4, 1, 1, 1, 4};
  int16_t input1_data[] = {-100, 0, 1234, -32768};
  int16_t input2_data[] = {-100, 1, 1234, 32767};
  bool expected[] = {true, false, true, false};
  bool output_data[4];

  anet_runtime::testing::TestComparisonInt(anet_runtime::Register_EQUAL(), dims,
                                     input1_data, dims, input2_data, expected,
                                     dims, output_data);
}

TEST(ComparisonsTest, NotEqualInt16) {
  int dims[] = {4, 1, 1, 1, 4};
  int16_t input1_data[] = {-100, 0, 1234, -32768};
  int16_t input2_data[] = {-100, 1, 1234, 32767};
  bool expected[] = {false, true, false, true};
  bool output_data[4];

  anet_runtime::testing::TestComparisonInt(anet_runtime::Register_NOT_EQUAL(), dims,
                                     input1_data, dims, input2_data, expected,
                                     dims, output_data);
}

TEST(ComparisonsTest, EqualQuantizedInt16WithBroadcast) {
  int input1_dim[] = {3, 1, 2, 3};
  int input2_dim[] = {1, 3};
  float input1_data[] = {1.0f, -2.0f, 3.5f, -1.0f, 2.0f, 0.0f};
  float input2_data[] = {1.0f, 2.0f, 0.0f};
  bool expected[] = {true, false, false, false, true, true};

  const float input1_scale = 0.5f;
  const float input2_scale = 0.25f;
  int16_t input1_quantized[6];
  int16_t input2_quantized[3];
  bool output_data[6];

  anet_runtime::testing::TestComparisonQuantizedInt16(
      anet_runtime::Register_EQUAL(), input1_dim, input1_data, input1_quantized,
      input1_scale, /*input1_zero_point=*/0, input2_dim, input2_data,
      input2_quantized, input2_scale, /*input2_zero_point=*/0, expected,
      input1_dim, output_data);
}

TEST(ComparisonsTest, NotEqualQuantizedInt16WithBroadcast) {
  int input1_dim[] = {3, 1, 2, 3};
  int input2_dim[] = {1, 3};
  float input1_data[] = {1.0f, -2.0f, 3.5f, -1.0f, 2.0f, 0.0f};
  float input2_data[] = {1.0f, 2.0f, 0.0f};
  bool expected[] = {false, true, true, true, false, false};

  const float input1_scale = 0.5f;
  const float input2_scale = 0.25f;
  int16_t input1_quantized[6];
  int16_t input2_quantized[3];
  bool output_data[6];

  anet_runtime::testing::TestComparisonQuantizedInt16(
      anet_runtime::Register_NOT_EQUAL(), input1_dim, input1_data, input1_quantized,
      input1_scale, /*input1_zero_point=*/0, input2_dim, input2_data,
      input2_quantized, input2_scale, /*input2_zero_point=*/0, expected,
      input1_dim, output_data);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
