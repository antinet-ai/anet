#include <string.h>

#include "python/anet_runtime_micro/python_ops_resolver.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad0_golden_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad0_input0_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad0_model_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad10_golden_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad10_input0_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad10_model_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad11_golden_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad11_input0_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad11_model_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad12_golden_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad12_input0_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad12_model_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad13_golden_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad13_input0_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad13_model_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad14_golden_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad14_input0_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad14_model_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad15_golden_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad15_input0_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad15_model_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad16_golden_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad16_input0_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad16_model_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad17_golden_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad17_input0_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad17_model_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad18_golden_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad18_input0_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad18_model_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad1_golden_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad1_input0_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad1_model_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad2_golden_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad2_input0_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad2_model_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad3_golden_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad3_input0_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad3_model_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad4_golden_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad4_input0_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad4_model_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad5_golden_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad5_input0_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad5_model_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad6_golden_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad6_input0_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad6_model_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad7_golden_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad7_input0_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad7_model_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad8_golden_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad8_input0_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad8_model_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad9_golden_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad9_input0_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/pad/pad9_model_data.h"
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
              const uint32_t input0_size, const int16_t* golden,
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

TEST(IntegrationTests, pad0_test) {
  anet_runtime::micro::RunModel(g_pad0_model_data, g_pad0_input0_int16_test_data,
                          g_pad0_input0_int16_test_data_size,
                          g_pad0_golden_int16_test_data,
                          g_pad0_golden_int16_test_data_size, "pad0 test");
}

TEST(IntegrationTests, pad1_test) {
  anet_runtime::micro::RunModel(g_pad1_model_data, g_pad1_input0_int16_test_data,
                          g_pad1_input0_int16_test_data_size,
                          g_pad1_golden_int16_test_data,
                          g_pad1_golden_int16_test_data_size, "pad1 test");
}

TEST(IntegrationTests, pad2_test) {
  anet_runtime::micro::RunModel(g_pad2_model_data, g_pad2_input0_int16_test_data,
                          g_pad2_input0_int16_test_data_size,
                          g_pad2_golden_int16_test_data,
                          g_pad2_golden_int16_test_data_size, "pad2 test");
}

TEST(IntegrationTests, pad3_test) {
  anet_runtime::micro::RunModel(g_pad3_model_data, g_pad3_input0_int16_test_data,
                          g_pad3_input0_int16_test_data_size,
                          g_pad3_golden_int16_test_data,
                          g_pad3_golden_int16_test_data_size, "pad3 test");
}

TEST(IntegrationTests, pad4_test) {
  anet_runtime::micro::RunModel(g_pad4_model_data, g_pad4_input0_int16_test_data,
                          g_pad4_input0_int16_test_data_size,
                          g_pad4_golden_int16_test_data,
                          g_pad4_golden_int16_test_data_size, "pad4 test");
}

TEST(IntegrationTests, pad5_test) {
  anet_runtime::micro::RunModel(g_pad5_model_data, g_pad5_input0_int16_test_data,
                          g_pad5_input0_int16_test_data_size,
                          g_pad5_golden_int16_test_data,
                          g_pad5_golden_int16_test_data_size, "pad5 test");
}

TEST(IntegrationTests, pad6_test) {
  anet_runtime::micro::RunModel(g_pad6_model_data, g_pad6_input0_int16_test_data,
                          g_pad6_input0_int16_test_data_size,
                          g_pad6_golden_int16_test_data,
                          g_pad6_golden_int16_test_data_size, "pad6 test");
}

TEST(IntegrationTests, pad7_test) {
  anet_runtime::micro::RunModel(g_pad7_model_data, g_pad7_input0_int16_test_data,
                          g_pad7_input0_int16_test_data_size,
                          g_pad7_golden_int16_test_data,
                          g_pad7_golden_int16_test_data_size, "pad7 test");
}

TEST(IntegrationTests, pad8_test) {
  anet_runtime::micro::RunModel(g_pad8_model_data, g_pad8_input0_int16_test_data,
                          g_pad8_input0_int16_test_data_size,
                          g_pad8_golden_int16_test_data,
                          g_pad8_golden_int16_test_data_size, "pad8 test");
}

TEST(IntegrationTests, pad9_test) {
  anet_runtime::micro::RunModel(g_pad9_model_data, g_pad9_input0_int16_test_data,
                          g_pad9_input0_int16_test_data_size,
                          g_pad9_golden_int16_test_data,
                          g_pad9_golden_int16_test_data_size, "pad9 test");
}

TEST(IntegrationTests, pad10_test) {
  anet_runtime::micro::RunModel(g_pad10_model_data, g_pad10_input0_int16_test_data,
                          g_pad10_input0_int16_test_data_size,
                          g_pad10_golden_int16_test_data,
                          g_pad10_golden_int16_test_data_size, "pad10 test");
}

TEST(IntegrationTests, pad11_test) {
  anet_runtime::micro::RunModel(g_pad11_model_data, g_pad11_input0_int16_test_data,
                          g_pad11_input0_int16_test_data_size,
                          g_pad11_golden_int16_test_data,
                          g_pad11_golden_int16_test_data_size, "pad11 test");
}

TEST(IntegrationTests, pad12_test) {
  anet_runtime::micro::RunModel(g_pad12_model_data, g_pad12_input0_int16_test_data,
                          g_pad12_input0_int16_test_data_size,
                          g_pad12_golden_int16_test_data,
                          g_pad12_golden_int16_test_data_size, "pad12 test");
}

TEST(IntegrationTests, pad13_test) {
  anet_runtime::micro::RunModel(g_pad13_model_data, g_pad13_input0_int16_test_data,
                          g_pad13_input0_int16_test_data_size,
                          g_pad13_golden_int16_test_data,
                          g_pad13_golden_int16_test_data_size, "pad13 test");
}

TEST(IntegrationTests, pad14_test) {
  anet_runtime::micro::RunModel(g_pad14_model_data, g_pad14_input0_int16_test_data,
                          g_pad14_input0_int16_test_data_size,
                          g_pad14_golden_int16_test_data,
                          g_pad14_golden_int16_test_data_size, "pad14 test");
}

TEST(IntegrationTests, pad15_test) {
  anet_runtime::micro::RunModel(g_pad15_model_data, g_pad15_input0_int16_test_data,
                          g_pad15_input0_int16_test_data_size,
                          g_pad15_golden_int16_test_data,
                          g_pad15_golden_int16_test_data_size, "pad15 test");
}

TEST(IntegrationTests, pad16_test) {
  anet_runtime::micro::RunModel(g_pad16_model_data, g_pad16_input0_int16_test_data,
                          g_pad16_input0_int16_test_data_size,
                          g_pad16_golden_int16_test_data,
                          g_pad16_golden_int16_test_data_size, "pad16 test");
}

TEST(IntegrationTests, pad17_test) {
  anet_runtime::micro::RunModel(g_pad17_model_data, g_pad17_input0_int16_test_data,
                          g_pad17_input0_int16_test_data_size,
                          g_pad17_golden_int16_test_data,
                          g_pad17_golden_int16_test_data_size, "pad17 test");
}

TEST(IntegrationTests, pad18_test) {
  anet_runtime::micro::RunModel(g_pad18_model_data, g_pad18_input0_int16_test_data,
                          g_pad18_input0_int16_test_data_size,
                          g_pad18_golden_int16_test_data,
                          g_pad18_golden_int16_test_data_size, "pad18 test");
}

ANET_RUNTIME_MICRO_TESTS_MAIN
