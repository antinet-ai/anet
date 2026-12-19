#include <cstring>

#include "anet_runtime/micro/micro_interpreter.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_mutable_op_resolver.h"
#include "anet_runtime/micro/models/person_detect_vela_model_data.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace {

// The Ethos-U custom operator encapsulates an offline Vela-compiled NPU
// command stream and weight stream for an entire subgraph. Testing the
// operator requires a valid Vela-compiled flatbuffer model. We use the
// frozen person_detect_vela model with deterministic synthetic input tensors
// to avoid circular dependencies on example applications.
constexpr int kTensorArenaSize = 136 * 1024;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

TEST(EthosUTest, InvokeVelaModelWithSyntheticData) {
  ANET_MICRO_RUNTIMERegistration* ethos_u_reg = anet_runtime::Register_ETHOSU();
  if (ethos_u_reg == nullptr) {
    MicroPrintf("Ethos-U is not supported on this platform. Skipping test.");
    return;
  }

  const anet_runtime::Model* model =
      ::anet_runtime::GetModel(g_person_detect_vela_model_data);
  EXPECT_EQ(model->version(), static_cast<uint32_t>(ANET_RUNTIME_SCHEMA_VERSION));

  anet_runtime::MicroMutableOpResolver<1> resolver;
  EXPECT_EQ(resolver.AddEthosU(), kAnetRuntimeOk);

  anet_runtime::MicroInterpreter interpreter(model, resolver, tensor_arena,
                                       kTensorArenaSize);
  EXPECT_EQ(interpreter.AllocateTensors(), kAnetRuntimeOk);

  AnetRuntimeTensor* input = interpreter.input(0);
  EXPECT_NE(input, nullptr);
  EXPECT_EQ(input->type, kAnetRuntimeInt8);

  // 1. Evaluate with all-zeros synthetic input.
  std::memset(input->data.int8, 0, input->bytes);
  EXPECT_EQ(interpreter.Invoke(), kAnetRuntimeOk);

  AnetRuntimeTensor* output = interpreter.output(0);
  EXPECT_NE(output, nullptr);
  EXPECT_EQ(output->type, kAnetRuntimeInt8);
  EXPECT_EQ(output->dims->size, 2);
  EXPECT_EQ(output->dims->data[1], 2);

  int8_t zero_out_0 = output->data.int8[0];
  int8_t zero_out_1 = output->data.int8[1];
  MicroPrintf("Synthetic zeros output: [%d, %d]", zero_out_0, zero_out_1);
  EXPECT_GT(zero_out_0, zero_out_1);

  // 2. Evaluate with non-zero synthetic pattern (ramp).
  for (size_t i = 0; i < input->bytes; ++i) {
    input->data.int8[i] = static_cast<int8_t>((i % 255) - 128);
  }
  EXPECT_EQ(interpreter.Invoke(), kAnetRuntimeOk);

  int8_t ramp_out_0 = output->data.int8[0];
  int8_t ramp_out_1 = output->data.int8[1];
  MicroPrintf("Synthetic ramp output: [%d, %d]", ramp_out_0, ramp_out_1);
  EXPECT_GT(ramp_out_1, ramp_out_0);
}

}  // namespace

ANET_RUNTIME_MICRO_TESTS_MAIN
