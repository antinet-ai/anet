#include <string.h>

#include "python/anet_runtime_micro/python_ops_resolver.h"
#include "anet_runtime/micro/integration_tests/seanet/sub/sub0_golden_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/sub/sub0_input0_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/sub/sub0_input1_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/sub/sub0_model_data.h"
#include "anet_runtime/micro/integration_tests/seanet/sub/sub1_golden_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/sub/sub1_input0_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/sub/sub1_input1_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/sub/sub1_model_data.h"
#include "anet_runtime/micro/integration_tests/seanet/sub/sub2_golden_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/sub/sub2_input0_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/sub/sub2_input1_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/sub/sub2_model_data.h"
#include "anet_runtime/micro/integration_tests/seanet/sub/sub3_golden_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/sub/sub3_input0_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/sub/sub3_input1_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/sub/sub3_model_data.h"
#include "anet_runtime/micro/integration_tests/seanet/sub/sub4_golden_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/sub/sub4_input0_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/sub/sub4_input1_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/sub/sub4_model_data.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_profiler.h"
#include "anet_runtime/micro/recording_micro_allocator.h"
#include "anet_runtime/micro/recording_micro_interpreter.h"
#include "anet_runtime/micro/system_setup.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

constexpr size_t kTensorArenaSize = 1024 * 100;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];
bool print_log = false;

namespace anet_runtime {
namespace micro {
namespace {

void RunModel(const uint8_t* model, const int16_t* input0,
              const uint32_t input0_size, const int16_t* input1,
              const uint32_t input1_size, const int16_t* golden,
              const uint32_t golden_size, const char* name) {
  InitializeTarget();
  MicroProfiler profiler;
  PythonOpsResolver op_resolver;

  MicroInterpreter interpreter(GetModel(model), op_resolver, tensor_arena,
                               kTensorArenaSize, nullptr, &profiler);
  interpreter.AllocateTensors();
  AnetRuntimeTensor* input_tensor0 = interpreter.input(0);
  EXPECT_EQ(input_tensor0->bytes, input0_size * sizeof(int16_t));
  memcpy(interpreter.input(0)->data.raw, input0, input_tensor0->bytes);
  AnetRuntimeTensor* input_tensor1 = interpreter.input(1);
  EXPECT_EQ(input_tensor1->bytes, input1_size * sizeof(int16_t));
  memcpy(interpreter.input(1)->data.raw, input1, input_tensor1->bytes);
  if (kAnetRuntimeOk != interpreter.Invoke()) {
    EXPECT_TRUE(false);
    return;
  }
  if (print_log) {
    profiler.Log();
  }
  MicroPrintf("");

  AnetRuntimeTensor* output_tensor = interpreter.output(0);
  EXPECT_EQ(output_tensor->bytes, golden_size * sizeof(int16_t));
  int16_t* output = ::anet_runtime::micro::GetTensorData<int16_t>(output_tensor);
  for (uint32_t i = 0; i < golden_size; i++) {
    // TODO(b/205046520): Better understand why AnetRuntime and ANET_MICRO_RUNTIME can sometimes be
    // off by 1.
    EXPECT_NEAR(golden[i], output[i], 1);
  }
}

}  // namespace
}  // namespace micro
}  // namespace anet_runtime

TEST(IntegrationTests, sub0_test) {
  anet_runtime::micro::RunModel(
      g_sub0_model_data, g_sub0_input0_int16_test_data,
      g_sub0_input0_int16_test_data_size, g_sub0_input1_int16_test_data,
      g_sub0_input1_int16_test_data_size, g_sub0_golden_int16_test_data,
      g_sub0_golden_int16_test_data_size, "sub0 test");
}

TEST(IntegrationTests, sub1_test) {
  anet_runtime::micro::RunModel(
      g_sub1_model_data, g_sub1_input0_int16_test_data,
      g_sub1_input0_int16_test_data_size, g_sub1_input1_int16_test_data,
      g_sub1_input1_int16_test_data_size, g_sub1_golden_int16_test_data,
      g_sub1_golden_int16_test_data_size, "sub1 test");
}

TEST(IntegrationTests, sub2_test) {
  anet_runtime::micro::RunModel(
      g_sub2_model_data, g_sub2_input0_int16_test_data,
      g_sub2_input0_int16_test_data_size, g_sub2_input1_int16_test_data,
      g_sub2_input1_int16_test_data_size, g_sub2_golden_int16_test_data,
      g_sub2_golden_int16_test_data_size, "sub2 test");
}

TEST(IntegrationTests, sub3_test) {
  anet_runtime::micro::RunModel(
      g_sub3_model_data, g_sub3_input0_int16_test_data,
      g_sub3_input0_int16_test_data_size, g_sub3_input1_int16_test_data,
      g_sub3_input1_int16_test_data_size, g_sub3_golden_int16_test_data,
      g_sub3_golden_int16_test_data_size, "sub3 test");
}

TEST(IntegrationTests, sub4_test) {
  anet_runtime::micro::RunModel(
      g_sub4_model_data, g_sub4_input0_int16_test_data,
      g_sub4_input0_int16_test_data_size, g_sub4_input1_int16_test_data,
      g_sub4_input1_int16_test_data_size, g_sub4_golden_int16_test_data,
      g_sub4_golden_int16_test_data_size, "sub4 test");
}

ANET_RUNTIME_MICRO_TESTS_MAIN
