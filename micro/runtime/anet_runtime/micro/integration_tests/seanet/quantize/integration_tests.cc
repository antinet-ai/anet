#include <string.h>

#include "python/anet_runtime_micro/python_ops_resolver.h"
#include "anet_runtime/micro/integration_tests/seanet/quantize/quantize0_golden_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/quantize/quantize0_input0_int32_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/quantize/quantize0_model_data.h"
#include "anet_runtime/micro/integration_tests/seanet/quantize/quantize1_golden_int32_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/quantize/quantize1_input0_int16_test_data.h"
#include "anet_runtime/micro/integration_tests/seanet/quantize/quantize1_model_data.h"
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

template <typename inputT, typename outputT>
void RunModel(const uint8_t* model, const inputT* input0,
              const uint32_t input0_size, const outputT* golden,
              const uint32_t golden_size, const char* name) {
  InitializeTarget();
  MicroProfiler profiler;
  PythonOpsResolver op_resolver;

  MicroInterpreter interpreter(GetModel(model), op_resolver, tensor_arena,
                               kTensorArenaSize, nullptr, &profiler);
  interpreter.AllocateTensors();
  AnetRuntimeTensor* input_tensor0 = interpreter.input(0);
  EXPECT_EQ(input_tensor0->bytes, input0_size * sizeof(inputT));
  memcpy(interpreter.input(0)->data.raw, input0, input_tensor0->bytes);
  if (kAnetRuntimeOk != interpreter.Invoke()) {
    EXPECT_TRUE(false);
    return;
  }
  if (print_log == true) {
    profiler.Log();
  }
  MicroPrintf("");

  AnetRuntimeTensor* output_tensor = interpreter.output(0);
  EXPECT_EQ(output_tensor->bytes, golden_size * sizeof(outputT));
  outputT* output = ::anet_runtime::micro::GetTensorData<outputT>(output_tensor);
  for (uint32_t i = 0; i < golden_size; i++) {
    // TODO(b/205046520): Better understand why AnetRuntime and ANET_MICRO_RUNTIME can sometimes be
    // off by 1.
    EXPECT_NEAR(golden[i], output[i], 1);
  }
}

}  // namespace
}  // namespace micro
}  // namespace anet_runtime

TEST(IntegrationTests, quantize0_test) {
  anet_runtime::micro::RunModel(
      g_quantize0_model_data, g_quantize0_input0_int32_test_data,
      g_quantize0_input0_int32_test_data_size,
      g_quantize0_golden_int16_test_data,
      g_quantize0_golden_int16_test_data_size, "quantize0 test");
}

TEST(IntegrationTests, quantize1_test) {
  anet_runtime::micro::RunModel(
      g_quantize1_model_data, g_quantize1_input0_int16_test_data,
      g_quantize1_input0_int16_test_data_size,
      g_quantize1_golden_int32_test_data,
      g_quantize1_golden_int32_test_data_size, "quantize1 test");
}

int main(int argc, char** argv) {
  anet_runtime::InitializeTest();
  if (argc > 2) {
    MicroPrintf("wrong number of command line args!\n");
    MicroPrintf("Correct way to run the test is :\n");
    MicroPrintf("if you want to print logs -> ./{PATH TO BINARY} print_logs\n");
    MicroPrintf("if don't want to print logs -> ./{PATH TO BINARY}\n");
  } else if ((argc == 2) && (strcmp(argv[1], "print_logs") == 0)) {
    print_log = true;
  }
  return RUN_ALL_TESTS();
}
