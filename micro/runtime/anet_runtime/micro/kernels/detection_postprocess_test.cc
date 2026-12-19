#include "flatbuffers/flexbuffers.h"
#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_mutable_op_resolver.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

// See: anet_runtime/micro/kernels/detection_postprocess_test/README.md
#include "anet_runtime/micro/kernels/detection_postprocess_flexbuffers_generated_data.h"

namespace anet_runtime {
namespace testing {
namespace {

// Common inputs and outputs.

int kInputShape1[] = {3, 1, 6, 4};
int kInputShape2[] = {3, 1, 6, 3};
int kInputShape3[] = {2, 6, 4};
int kOutputShape1[] = {3, 1, 3, 4};
int kOutputShape2[] = {2, 1, 3};
int kOutputShape3[] = {2, 1, 3};
int kOutputShape4[] = {1, 1};

// six boxes in center-size encoding
constexpr float kInputData1[] = {
    0.0, 0.0,  0.0, 0.0,  // box #1
    0.0, 1.0,  0.0, 0.0,  // box #2
    0.0, -1.0, 0.0, 0.0,  // box #3
    0.0, 0.0,  0.0, 0.0,  // box #4
    0.0, 1.0,  0.0, 0.0,  // box #5
    0.0, 0.0,  0.0, 0.0   // box #6
};

// class scores - two classes with background
constexpr float kInputData2[] = {0., .9,  .8,  0., .75, .72, 0., .6, .5,
                                 0., .93, .95, 0., .5,  .4,  0., .3, .2};

// six anchors in center-size encoding
constexpr float kInputData3[] = {
    0.5, 0.5,   1.0, 1.0,  // anchor #1
    0.5, 0.5,   1.0, 1.0,  // anchor #2
    0.5, 0.5,   1.0, 1.0,  // anchor #3
    0.5, 10.5,  1.0, 1.0,  // anchor #4
    0.5, 10.5,  1.0, 1.0,  // anchor #5
    0.5, 100.5, 1.0, 1.0   // anchor #6
};
// Same boxes in box-corner encoding:
// { 0.0, 0.0, 1.0, 1.0,
//   0.0, 0.1, 1.0, 1.1,
//   0.0, -0.1, 1.0, 0.9,
//   0.0, 10.0, 1.0, 11.0,
//   0.0, 10.1, 1.0, 11.1,
//   0.0, 100.0, 1.0, 101.0}

constexpr float kGolden1[] = {0.0, 10.0, 1.0, 11.0,  0.0, 0.0,
                              1.0, 1.0,  0.0, 100.0, 1.0, 101.0};
constexpr float kGolden2[] = {1, 0, 0};
constexpr float kGolden3[] = {0.95, 0.9, 0.3};
constexpr float kGolden4[] = {3.0};

void TestDetectionPostprocess(int* input_dims_data1, const float* input_data1,
                              int* input_dims_data2, const float* input_data2,
                              int* input_dims_data3, const float* input_data3,
                              int* output_dims_data1, float* output_data1,
                              int* output_dims_data2, float* output_data2,
                              int* output_dims_data3, float* output_data3,
                              int* output_dims_data4, float* output_data4,
                              const float* golden1, const float* golden2,
                              const float* golden3, const float* golden4,
                              const float tolerance, bool use_regular_nms) {
  AnetRuntimeIntArray* input_dims1 = IntArrayFromInts(input_dims_data1);
  AnetRuntimeIntArray* input_dims2 = IntArrayFromInts(input_dims_data2);
  AnetRuntimeIntArray* input_dims3 = IntArrayFromInts(input_dims_data3);
  AnetRuntimeIntArray* output_dims1 = IntArrayFromInts(output_dims_data1);
  AnetRuntimeIntArray* output_dims2 = IntArrayFromInts(output_dims_data2);
  AnetRuntimeIntArray* output_dims3 = IntArrayFromInts(output_dims_data3);
  AnetRuntimeIntArray* output_dims4 = IntArrayFromInts(output_dims_data4);

  constexpr int inputs_size = 3;
  constexpr int outputs_size = 4;
  constexpr int tensors_size = inputs_size + outputs_size;

  AnetRuntimeTensor tensors[tensors_size];
  tensors[0] = CreateTensor(input_data1, input_dims1);
  tensors[1] = CreateTensor(input_data2, input_dims2);
  tensors[2] = CreateTensor(input_data3, input_dims3);
  tensors[3] = CreateTensor(output_data1, output_dims1);
  tensors[4] = CreateTensor(output_data2, output_dims2);
  tensors[5] = CreateTensor(output_data3, output_dims3);
  tensors[6] = CreateTensor(output_data4, output_dims4);

  MicroMutableOpResolver<1> resolver;
  EXPECT_EQ(resolver.AddDetectionPostprocess(), kAnetRuntimeOk);
  const ANET_MICRO_RUNTIMERegistration* registration =
      resolver.FindOp("TFLite_Detection_PostProcess");
  EXPECT_NE(registration, nullptr);

  int inputs_array_data[] = {3, 0, 1, 2};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {4, 3, 4, 5, 6};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(outputs_array_data);

  micro::KernelRunner runner(*registration, tensors, tensors_size, inputs_array,
                             outputs_array, nullptr);

  // Using generated data as input to operator.
  int data_size = 0;
  const unsigned char* init_data = nullptr;
  if (use_regular_nms) {
    init_data = g_gen_data_regular_nms;
    data_size = g_gen_data_size_regular_nms;
  } else {
    init_data = g_gen_data_none_regular_nms;
    data_size = g_gen_data_size_none_regular_nms;
  }

  // AnetRuntime uses a char* for the raw bytes whereas flexbuffers use an unsigned
  // char*. This small discrepancy results in compiler warnings unless we
  // reinterpret_cast right before passing in the flexbuffer bytes to the
  // KernelRunner.
  EXPECT_EQ(kAnetRuntimeOk,
            runner.InitAndPrepare(reinterpret_cast<const char*>(init_data),
                                  data_size));

  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());

  int output_elements_count1 = ElementCount(*tensors[3].dims);
  int output_elements_count2 = ElementCount(*tensors[4].dims);
  int output_elements_count3 = ElementCount(*tensors[5].dims);
  int output_elements_count4 = ElementCount(*tensors[6].dims);

  for (int i = 0; i < output_elements_count1; ++i) {
    EXPECT_NEAR(golden1[i], output_data1[i], tolerance);
  }
  for (int i = 0; i < output_elements_count2; ++i) {
    EXPECT_NEAR(golden2[i], output_data2[i], tolerance);
  }
  for (int i = 0; i < output_elements_count3; ++i) {
    EXPECT_NEAR(golden3[i], output_data3[i], tolerance);
  }
  for (int i = 0; i < output_elements_count4; ++i) {
    EXPECT_NEAR(golden4[i], output_data4[i], tolerance);
  }
}
}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(DetectionPostprocessTest, DetectionPostprocessFloatFastNMS) {
  float output_data1[12];
  float output_data2[3];
  float output_data3[3];
  float output_data4[1];

  anet_runtime::testing::TestDetectionPostprocess(
      anet_runtime::testing::kInputShape1, anet_runtime::testing::kInputData1,
      anet_runtime::testing::kInputShape2, anet_runtime::testing::kInputData2,
      anet_runtime::testing::kInputShape3, anet_runtime::testing::kInputData3,
      anet_runtime::testing::kOutputShape1, output_data1,
      anet_runtime::testing::kOutputShape2, output_data2,
      anet_runtime::testing::kOutputShape3, output_data3,
      anet_runtime::testing::kOutputShape4, output_data4, anet_runtime::testing::kGolden1,
      anet_runtime::testing::kGolden2, anet_runtime::testing::kGolden3,
      anet_runtime::testing::kGolden4,
      /* tolerance */ 0, /* Use regular NMS: */ false);
}

TEST(DetectionPostprocessTest, DetectionPostprocessFloatRegularNMS) {
  float output_data1[12];
  float output_data2[3];
  float output_data3[3];
  float output_data4[1];
  const float kGolden1[] = {0.0, 10.0, 1.0, 11.0, 0.0, 10.0,
                            1.0, 11.0, 0.0, 0.0,  0.0, 0.0};
  const float kGolden3[] = {0.95, 0.9, 0.0};
  const float kGolden4[] = {2.0};

  anet_runtime::testing::TestDetectionPostprocess(
      anet_runtime::testing::kInputShape1, anet_runtime::testing::kInputData1,
      anet_runtime::testing::kInputShape2, anet_runtime::testing::kInputData2,
      anet_runtime::testing::kInputShape3, anet_runtime::testing::kInputData3,
      anet_runtime::testing::kOutputShape1, output_data1,
      anet_runtime::testing::kOutputShape2, output_data2,
      anet_runtime::testing::kOutputShape3, output_data3,
      anet_runtime::testing::kOutputShape4, output_data4, kGolden1,
      anet_runtime::testing::kGolden2, kGolden3, kGolden4,
      /* tolerance */ 1e-1, /* Use regular NMS: */ true);
}

TEST(DetectionPostprocessTest,
     DetectionPostprocessFloatFastNMSwithNoBackgroundClassAndKeypoints) {
  int kInputShape1[] = {3, 1, 6, 5};
  int kInputShape2[] = {3, 1, 6, 2};

  // six boxes in center-size encoding
  const float kInputData1[] = {
      0.0, 0.0,  0.0, 0.0, 1.0,  // box #1
      0.0, 1.0,  0.0, 0.0, 1.0,  // box #2
      0.0, -1.0, 0.0, 0.0, 1.0,  // box #3
      0.0, 0.0,  0.0, 0.0, 1.0,  // box #4
      0.0, 1.0,  0.0, 0.0, 1.0,  // box #5
      0.0, 0.0,  0.0, 0.0, 1.0,  // box #6
  };

  // class scores - two classes without background
  const float kInputData2[] = {.9,  .8,  .75, .72, .6, .5,
                               .93, .95, .5,  .4,  .3, .2};

  float output_data1[12];
  float output_data2[3];
  float output_data3[3];
  float output_data4[1];

  anet_runtime::testing::TestDetectionPostprocess(
      kInputShape1, kInputData1, kInputShape2, kInputData2,
      anet_runtime::testing::kInputShape3, anet_runtime::testing::kInputData3,
      anet_runtime::testing::kOutputShape1, output_data1,
      anet_runtime::testing::kOutputShape2, output_data2,
      anet_runtime::testing::kOutputShape3, output_data3,
      anet_runtime::testing::kOutputShape4, output_data4, anet_runtime::testing::kGolden1,
      anet_runtime::testing::kGolden2, anet_runtime::testing::kGolden3,
      anet_runtime::testing::kGolden4,
      /* tolerance */ 0, /* Use regular NMS: */ false);
}

TEST(DetectionPostprocessTest,
     DetectionPostprocessFloatRegularNMSwithNoBackgroundClassAndKeypoints) {
  int kInputShape2[] = {3, 1, 6, 2};

  // class scores - two classes without background
  const float kInputData2[] = {.9,  .8,  .75, .72, .6, .5,
                               .93, .95, .5,  .4,  .3, .2};

  const float kGolden1[] = {0.0, 10.0, 1.0, 11.0, 0.0, 10.0,
                            1.0, 11.0, 0.0, 0.0,  0.0, 0.0};
  const float kGolden3[] = {0.95, 0.9, 0.0};
  const float kGolden4[] = {2.0};

  float output_data1[12];
  float output_data2[3];
  float output_data3[3];
  float output_data4[1];

  anet_runtime::testing::TestDetectionPostprocess(
      anet_runtime::testing::kInputShape1, anet_runtime::testing::kInputData1, kInputShape2,
      kInputData2, anet_runtime::testing::kInputShape3, anet_runtime::testing::kInputData3,
      anet_runtime::testing::kOutputShape1, output_data1,
      anet_runtime::testing::kOutputShape2, output_data2,
      anet_runtime::testing::kOutputShape3, output_data3,
      anet_runtime::testing::kOutputShape4, output_data4, kGolden1,
      anet_runtime::testing::kGolden2, kGolden3, kGolden4,
      /* tolerance */ 1e-1, /* Use regular NMS: */ true);
}

TEST(DetectionPostprocessTest,
     DetectionPostprocessFloatFastNMSWithBackgroundClassAndKeypoints) {
  int kInputShape1[] = {3, 1, 6, 5};

  // six boxes in center-size encoding
  const float kInputData1[] = {
      0.0, 0.0,  0.0, 0.0, 1.0,  // box #1
      0.0, 1.0,  0.0, 0.0, 1.0,  // box #2
      0.0, -1.0, 0.0, 0.0, 1.0,  // box #3
      0.0, 0.0,  0.0, 0.0, 1.0,  // box #4
      0.0, 1.0,  0.0, 0.0, 1.0,  // box #5
      0.0, 0.0,  0.0, 0.0, 1.0,  // box #6
  };

  float output_data1[12];
  float output_data2[3];
  float output_data3[3];
  float output_data4[1];

  anet_runtime::testing::TestDetectionPostprocess(
      kInputShape1, kInputData1, anet_runtime::testing::kInputShape2,
      anet_runtime::testing::kInputData2, anet_runtime::testing::kInputShape3,
      anet_runtime::testing::kInputData3, anet_runtime::testing::kOutputShape1,
      output_data1, anet_runtime::testing::kOutputShape2, output_data2,
      anet_runtime::testing::kOutputShape3, output_data3,
      anet_runtime::testing::kOutputShape4, output_data4, anet_runtime::testing::kGolden1,
      anet_runtime::testing::kGolden2, anet_runtime::testing::kGolden3,
      anet_runtime::testing::kGolden4,
      /* tolerance */ 0, /* Use regular NMS: */ false);
}

TEST(
    DetectionPostprocessTest,
    DetectionPostprocessFloatFNMSSwithNoBackgroundClassAndKeypointsStableSort) {
  int kInputShape1[] = {3, 1, 6, 5};
  int kInputShape2[] = {3, 1, 6, 2};

  // six boxes in center-size encoding
  const float kInputData1[] = {
      0.0, 0.0,  0.0, 0.0, 1.0,  // box #1
      0.0, 1.0,  0.0, 0.0, 1.0,  // box #2
      0.0, -1.0, 0.0, 0.0, 1.0,  // box #3
      0.0, 0.0,  0.0, 0.0, 1.0,  // box #4
      0.0, 1.0,  0.0, 0.0, 1.0,  // box #5
      0.0, 0.0,  0.0, 0.0, 1.0,  // box #6
  };

  // class scores - two classes without background
  const float kInputData2[] = {0.015625, 0.007812, 0.003906, 0.015625,
                               0.015625, 0.007812, 0.019531, 0.019531,
                               0.007812, 0.003906, 0.003906, 0.003906};
  float output_data1[12];
  float output_data2[3];
  float output_data3[3];
  float output_data4[1];

  const float kGolden2[] = {0, 0, 0};
  const float kGolden3[] = {0.0196078, 0.0156863, 0.00392157};

  anet_runtime::testing::TestDetectionPostprocess(
      kInputShape1, kInputData1, kInputShape2, kInputData2,
      anet_runtime::testing::kInputShape3, anet_runtime::testing::kInputData3,
      anet_runtime::testing::kOutputShape1, output_data1,
      anet_runtime::testing::kOutputShape2, output_data2,
      anet_runtime::testing::kOutputShape3, output_data3,
      anet_runtime::testing::kOutputShape4, output_data4, anet_runtime::testing::kGolden1,
      kGolden2, kGolden3, anet_runtime::testing::kGolden4,
      /* tolerance */ 3e-1, /* Use regular NMS: */ false);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
