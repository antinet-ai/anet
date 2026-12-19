#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/circular_buffer_flexbuffers_generated_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/kernels/micro_ops.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

constexpr int kRunPeriod = 2;

}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(CircularBufferTest, OutputTensorLength4) {
  constexpr int depth = 3;
  constexpr int num_slots = 4;
  int8_t input_data[depth];
  int8_t output_data[depth * num_slots];

  memset(output_data, 0, sizeof(output_data));

  // There are four input dimensions - [1, 1, 1, depth].
  int input_dims[] = {4, 1, 1, 1, depth};
  // There are four output dimensions - [1, num_slots, 1, depth].
  int output_dims[] = {4, 1, num_slots, 1, depth};

  AnetRuntimeIntArray* input_tensor_dims =
      anet_runtime::testing::IntArrayFromInts(input_dims);
  AnetRuntimeIntArray* output_tensor_dims =
      anet_runtime::testing::IntArrayFromInts(output_dims);

  const int output_dims_count = anet_runtime::ElementCount(*output_tensor_dims);

  constexpr int inputs_size = 2;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  AnetRuntimeTensor tensors[tensors_size] = {
      anet_runtime::testing::CreateQuantizedTensor(input_data, input_tensor_dims, 1,
                                             0),
      anet_runtime::testing::CreateQuantizedTensor(output_data, output_tensor_dims, 1,
                                             0),
  };

  // There is one input - tensor 0.
  int inputs_array_data[] = {1, 0};
  AnetRuntimeIntArray* inputs_array =
      anet_runtime::testing::IntArrayFromInts(inputs_array_data);
  // There is one output - tensor 1.
  int outputs_array_data[] = {1, 1};
  AnetRuntimeIntArray* outputs_array =
      anet_runtime::testing::IntArrayFromInts(outputs_array_data);

  const ANET_MICRO_RUNTIMERegistration* registration = anet_runtime::Register_CIRCULAR_BUFFER();
  anet_runtime::micro::KernelRunner runner = anet_runtime::micro::KernelRunner(
      *registration, tensors, tensors_size, inputs_array, outputs_array,
      /*builtin_data=*/nullptr);
  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());

  const int8_t goldens[5][16] = {{0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3},
                                 {0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6},
                                 {0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9},
                                 {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12},
                                 {4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}};

  // Expect the circular buffer to run every other invoke for 4xN output.
  for (int i = 0; i < 5; i++) {
    for (int j = 0; j < depth; j++) {
      input_data[j] = i * depth + j + 1;
    }
    AnetRuntimeStatus status = runner.Invoke();

    for (int j = 0; j < output_dims_count; ++j) {
      EXPECT_EQ(goldens[i][j], output_data[j]);
    }

    // Every kRunPeriod iterations, the circular buffer should return kAnetRuntimeOk.
    if (i % anet_runtime::testing::kRunPeriod == anet_runtime::testing::kRunPeriod - 1) {
      EXPECT_EQ(kAnetRuntimeOk, status);
    } else {
      EXPECT_EQ(anet_runtime::kAnetRuntimeAbort, status);
    }
  }
}

TEST(CircularBufferTest, OutputTensorOnEveryIterationLength4) {
  constexpr int depth = 3;
  constexpr int num_slots = 4;
  int8_t input_data[depth];
  int8_t output_data[depth * num_slots];

  memset(output_data, 0, sizeof(output_data));

  // There are four input dimensions - [1, 1, 1, depth].
  int input_dims[] = {4, 1, 1, 1, depth};
  // There are four output dimensions - [1, num_slots, 1, depth].
  int output_dims[] = {4, 1, num_slots, 1, depth};

  AnetRuntimeIntArray* input_tensor_dims =
      anet_runtime::testing::IntArrayFromInts(input_dims);
  AnetRuntimeIntArray* output_tensor_dims =
      anet_runtime::testing::IntArrayFromInts(output_dims);

  const int output_dims_count = anet_runtime::ElementCount(*output_tensor_dims);

  constexpr int inputs_size = 2;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  AnetRuntimeTensor tensors[tensors_size] = {
      anet_runtime::testing::CreateQuantizedTensor(input_data, input_tensor_dims, 1,
                                             0),
      anet_runtime::testing::CreateQuantizedTensor(output_data, output_tensor_dims, 1,
                                             0),
  };

  // There is one input - tensor 0.
  int inputs_array_data[] = {1, 0};
  AnetRuntimeIntArray* inputs_array =
      anet_runtime::testing::IntArrayFromInts(inputs_array_data);
  // There is one output - tensor 1.
  int outputs_array_data[] = {1, 1};
  AnetRuntimeIntArray* outputs_array =
      anet_runtime::testing::IntArrayFromInts(outputs_array_data);

  const ANET_MICRO_RUNTIMERegistration* registration = anet_runtime::Register_CIRCULAR_BUFFER();
  anet_runtime::micro::KernelRunner runner = anet_runtime::micro::KernelRunner(
      *registration, tensors, tensors_size, inputs_array, outputs_array,
      /*builtin_data=*/nullptr);

  EXPECT_EQ(kAnetRuntimeOk,
            runner.InitAndPrepare(reinterpret_cast<const char*>(
                                      g_gen_data_circular_buffer_config),
                                  g_gen_data_size_circular_buffer_config));

  const int8_t goldens[5][16] = {{0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3},
                                 {0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6},
                                 {0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9},
                                 {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12},
                                 {4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}};

  // Expect the circular buffer to run every other invoke for 4xN output.
  for (int i = 0; i < 5; i++) {
    for (int j = 0; j < depth; j++) {
      input_data[j] = i * depth + j + 1;
    }
    AnetRuntimeStatus status = runner.Invoke();
    EXPECT_EQ(kAnetRuntimeOk, status);

    for (int j = 0; j < output_dims_count; ++j) {
      EXPECT_EQ(goldens[i][j], output_data[j]);
    }
  }
}

TEST(CircularBufferTest, OutputTensorLength5) {
  constexpr int depth = 4;
  constexpr int num_slots = 5;
  int8_t input_data[depth];
  int8_t output_data[depth * num_slots];

  memset(output_data, 0, sizeof(output_data));
  int input_dims[] = {4, 1, 1, 1, depth};
  int output_dims[] = {4, 1, num_slots, 1, depth};
  AnetRuntimeIntArray* input_tensor_dims =
      anet_runtime::testing::IntArrayFromInts(input_dims);
  AnetRuntimeIntArray* output_tensor_dims =
      anet_runtime::testing::IntArrayFromInts(output_dims);

  const int output_dims_count = anet_runtime::ElementCount(*output_tensor_dims);

  constexpr int inputs_size = 2;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  AnetRuntimeTensor tensors[tensors_size] = {
      anet_runtime::testing::CreateQuantizedTensor(input_data, input_tensor_dims, 1,
                                             0),
      anet_runtime::testing::CreateQuantizedTensor(output_data, output_tensor_dims, 1,
                                             0),
  };

  // There is one input - tensor 0.
  int inputs_array_data[] = {1, 0};
  AnetRuntimeIntArray* inputs_array =
      anet_runtime::testing::IntArrayFromInts(inputs_array_data);
  // There is one output - tensor 1.
  int outputs_array_data[] = {1, 1};
  AnetRuntimeIntArray* outputs_array =
      anet_runtime::testing::IntArrayFromInts(outputs_array_data);

  const ANET_MICRO_RUNTIMERegistration* registration = anet_runtime::Register_CIRCULAR_BUFFER();
  anet_runtime::micro::KernelRunner runner = anet_runtime::micro::KernelRunner(
      *registration, tensors, tensors_size, inputs_array, outputs_array,
      /*builtin_data=*/nullptr);
  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());

  const int8_t goldens[6][20] = {
      {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4},
      {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8},
      {0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12},
      {0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
      {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20},
      {5,  6,  7,  8,  9,  10, 11, 12, 13, 14,
       15, 16, 17, 18, 19, 20, 21, 22, 23, 24}};

  // Expect circular buffer to run every cycle for 5xN output.
  for (int i = 0; i < 6; i++) {
    for (int j = 0; j < depth; j++) {
      input_data[j] = i * depth + j + 1;
    }
    EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());

    for (int j = 0; j < output_dims_count; ++j) {
      EXPECT_EQ(goldens[i][j], output_data[j]);
    }
  }
}

TEST(CircularBufferTest, Reset) {
  int8_t in = 0, out[2] = {0};
  int in_dims[] = {4, 1, 1, 1, 1}, out_dims[] = {4, 1, 2, 1, 1};
  AnetRuntimeTensor tensors[] = {
      anet_runtime::testing::CreateQuantizedTensor(
          &in, anet_runtime::testing::IntArrayFromInts(in_dims), 1, 0),
      anet_runtime::testing::CreateQuantizedTensor(
          out, anet_runtime::testing::IntArrayFromInts(out_dims), 1, 0),
  };
  int ins[] = {1, 0}, outs[] = {1, 1};
  anet_runtime::micro::KernelRunner runner(
      *anet_runtime::Register_CIRCULAR_BUFFER(), tensors, 2,
      anet_runtime::testing::IntArrayFromInts(ins),
      anet_runtime::testing::IntArrayFromInts(outs), nullptr);

  ASSERT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(anet_runtime::kAnetRuntimeAbort, runner.Invoke());
  EXPECT_EQ(kAnetRuntimeOk, runner.Reset());
  EXPECT_EQ(anet_runtime::kAnetRuntimeAbort, runner.Invoke());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());
}

TEST(CircularBufferTest, DualOutput) {
  constexpr int depth = 3;
  constexpr int num_slots = 4;
  int8_t input_data[depth];
  int8_t output_data[depth * num_slots] = {0};
  bool valid_data[1] = {false};

  int input_dims[] = {4, 1, 1, 1, depth};
  int output_dims[] = {4, 1, num_slots, 1, depth};
  int valid_dims[] = {1, 1};

  AnetRuntimeTensor tensors[] = {
      anet_runtime::testing::CreateQuantizedTensor(
          input_data, anet_runtime::testing::IntArrayFromInts(input_dims), 1, 0),
      anet_runtime::testing::CreateQuantizedTensor(
          output_data, anet_runtime::testing::IntArrayFromInts(output_dims), 1, 0),
      anet_runtime::testing::CreateTensor(
          valid_data, anet_runtime::testing::IntArrayFromInts(valid_dims)),
  };

  int ins[] = {1, 0};
  int outs[] = {2, 1, 2};
  anet_runtime::micro::KernelRunner runner(
      *anet_runtime::Register_CIRCULAR_BUFFER(), tensors, 3,
      anet_runtime::testing::IntArrayFromInts(ins),
      anet_runtime::testing::IntArrayFromInts(outs), nullptr);

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());

  // Cycle 0: valid is false
  for (int j = 0; j < depth; ++j) input_data[j] = j + 1;
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());
  EXPECT_FALSE(valid_data[0]);

  // Reset restores countdown
  EXPECT_EQ(kAnetRuntimeOk, runner.Reset());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());
  EXPECT_FALSE(valid_data[0]);

  // Cycle 1: valid is true
  for (int j = 0; j < depth; ++j) input_data[j] = depth + j + 1;
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());
  EXPECT_TRUE(valid_data[0]);

  // Cycle 2: valid is false
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());
  EXPECT_FALSE(valid_data[0]);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
