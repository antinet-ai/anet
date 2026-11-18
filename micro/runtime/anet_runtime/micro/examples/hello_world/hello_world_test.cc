#include <math.h>

#include "anet_runtime/micro/examples/hello_world/models/hello_world_float_model_data.h"
#include "anet_runtime/micro/examples/hello_world/models/hello_world_int8_model_data.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_interpreter.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_mutable_op_resolver.h"
#include "anet_runtime/micro/micro_profiler.h"
#include "anet_runtime/micro/recording_micro_interpreter.h"
#include "anet_runtime/micro/system_setup.h"

namespace {
using HelloWorldOpResolver = anet_runtime::MicroMutableOpResolver<1>;

AnetRuntimeStatus RegisterOps(HelloWorldOpResolver& op_resolver) {
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddFullyConnected());
  return kAnetRuntimeOk;
}
}  // namespace

AnetRuntimeStatus ProfileMemoryAndLatency() {
  anet_runtime::MicroProfiler profiler;
  HelloWorldOpResolver op_resolver;
  ANET_RUNTIME_ENSURE_STATUS(RegisterOps(op_resolver));

  // Arena size just a round number. The exact arena usage can be determined
  // using the RecordingMicroInterpreter.
  constexpr int kTensorArenaSize = 3000;
  uint8_t tensor_arena[kTensorArenaSize];
  constexpr int kNumResourceVariables = 24;

  anet_runtime::RecordingMicroAllocator* allocator(
      anet_runtime::RecordingMicroAllocator::Create(tensor_arena, kTensorArenaSize));
  anet_runtime::RecordingMicroInterpreter interpreter(
      anet_runtime::GetModel(g_hello_world_float_model_data), op_resolver, allocator,
      anet_runtime::MicroResourceVariables::Create(allocator, kNumResourceVariables),
      &profiler);

  ANET_RUNTIME_ENSURE_STATUS(interpreter.AllocateTensors());
  ANET_RUNTIME_CHECK_EQ(interpreter.inputs_size(), 1);
  interpreter.input(0)->data.f[0] = 1.f;
  ANET_RUNTIME_ENSURE_STATUS(interpreter.Invoke());

  MicroPrintf("");  // Print an empty new line
  profiler.LogTicksPerTagCsv();

  MicroPrintf("");  // Print an empty new line
  interpreter.GetMicroAllocator().PrintAllocations();
  return kAnetRuntimeOk;
}

AnetRuntimeStatus LoadFloatModelAndPerformInference() {
  const anet_runtime::Model* model =
      ::anet_runtime::GetModel(g_hello_world_float_model_data);
  ANET_RUNTIME_CHECK_EQ(model->version(), ANET_RUNTIME_SCHEMA_VERSION);

  HelloWorldOpResolver op_resolver;
  ANET_RUNTIME_ENSURE_STATUS(RegisterOps(op_resolver));

  // Arena size just a round number. The exact arena usage can be determined
  // using the RecordingMicroInterpreter.
  constexpr int kTensorArenaSize = 3000;
  uint8_t tensor_arena[kTensorArenaSize];

  anet_runtime::MicroInterpreter interpreter(model, op_resolver, tensor_arena,
                                       kTensorArenaSize);
  ANET_RUNTIME_ENSURE_STATUS(interpreter.AllocateTensors());

  // Check if the predicted output is within a small range of the
  // expected output
  float epsilon = 0.05f;
  constexpr int kNumTestValues = 4;
  float golden_inputs[kNumTestValues] = {0.f, 1.f, 3.f, 5.f};

  for (int i = 0; i < kNumTestValues; ++i) {
    interpreter.input(0)->data.f[0] = golden_inputs[i];
    ANET_RUNTIME_ENSURE_STATUS(interpreter.Invoke());
    float y_pred = interpreter.output(0)->data.f[0];
    ANET_RUNTIME_CHECK_LE(abs(sin(golden_inputs[i]) - y_pred), epsilon);
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus LoadQuantModelAndPerformInference() {
  // Map the model into a usable data structure. This doesn't involve any
  // copying or parsing, it's a very lightweight operation.
  const anet_runtime::Model* model =
      ::anet_runtime::GetModel(g_hello_world_int8_model_data);
  ANET_RUNTIME_CHECK_EQ(model->version(), ANET_RUNTIME_SCHEMA_VERSION);

  HelloWorldOpResolver op_resolver;
  ANET_RUNTIME_ENSURE_STATUS(RegisterOps(op_resolver));

  // Arena size just a round number. The exact arena usage can be determined
  // using the RecordingMicroInterpreter.
  constexpr int kTensorArenaSize = 3000;
  uint8_t tensor_arena[kTensorArenaSize];

  anet_runtime::MicroInterpreter interpreter(model, op_resolver, tensor_arena,
                                       kTensorArenaSize);

  ANET_RUNTIME_ENSURE_STATUS(interpreter.AllocateTensors());

  AnetRuntimeTensor* input = interpreter.input(0);
  ANET_RUNTIME_CHECK_NE(input, nullptr);

  AnetRuntimeTensor* output = interpreter.output(0);
  ANET_RUNTIME_CHECK_NE(output, nullptr);

  float output_scale = output->params.scale;
  int output_zero_point = output->params.zero_point;

  // Check if the predicted output is within a small range of the
  // expected output
  float epsilon = 0.05;

  constexpr int kNumTestValues = 4;
  float golden_inputs_float[kNumTestValues] = {0.77, 1.57, 2.3, 3.14};

  // The int8 values are calculated using the following formula
  // (golden_inputs_float[i] / input->params.scale + input->params.zero_point)
  int8_t golden_inputs_int8[kNumTestValues] = {-96, -63, -34, 0};

  for (int i = 0; i < kNumTestValues; ++i) {
    input->data.int8[0] = golden_inputs_int8[i];
    ANET_RUNTIME_ENSURE_STATUS(interpreter.Invoke());
    float y_pred = (output->data.int8[0] - output_zero_point) * output_scale;
    ANET_RUNTIME_CHECK_LE(abs(sin(golden_inputs_float[i]) - y_pred), epsilon);
  }

  return kAnetRuntimeOk;
}

int main(int argc, char* argv[]) {
  anet_runtime::InitializeTarget();
  ANET_RUNTIME_ENSURE_STATUS(ProfileMemoryAndLatency());
  ANET_RUNTIME_ENSURE_STATUS(LoadFloatModelAndPerformInference());
  ANET_RUNTIME_ENSURE_STATUS(LoadQuantModelAndPerformInference());
  MicroPrintf("~~~ALL TESTS PASSED~~~\n");
  return kAnetRuntimeOk;
}
