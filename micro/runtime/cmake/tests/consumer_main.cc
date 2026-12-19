#include <cstddef>
#include <cstdint>
#include <cstring>

#include "models/simple_add_model_model_data.h"
#include "anet_runtime/micro/c/common.h"
#include "anet_runtime/micro/micro_interpreter.h"
#include "anet_runtime/micro/micro_mutable_op_resolver.h"
#ifdef ANET_MICRO_RUNTIME_SMOKE_TEST_SIGNAL
#include "signal/micro/kernels/rfft.h"
#endif

int main() {
  const anet_runtime::Model* model = anet_runtime::GetModel(g_simple_add_model_model_data);
  if (model == nullptr) {
    return 1;
  }

  anet_runtime::MicroMutableOpResolver<2> resolver;
  if (resolver.AddAdd() != kAnetRuntimeOk) {
    return 2;
  }
#ifdef ANET_MICRO_RUNTIME_SMOKE_TEST_SIGNAL
  if (resolver.AddRfft() != kAnetRuntimeOk) {
    return 3;
  }
#endif

  alignas(16) static uint8_t arena[128 * 1024];
  anet_runtime::MicroInterpreter interpreter(model, resolver, arena, sizeof(arena));
  if (interpreter.AllocateTensors() != kAnetRuntimeOk) {
    return 4;
  }

  for (size_t i = 0; i < interpreter.inputs_size(); ++i) {
    AnetRuntimeTensor* input = interpreter.input(i);
    if (input == nullptr || input->data.raw == nullptr) {
      return 5;
    }
    std::memset(input->data.raw, 0, input->bytes);
  }

  if (interpreter.Invoke() != kAnetRuntimeOk) {
    return 6;
  }

  const AnetRuntimeTensor* output = interpreter.output(0);
  if (output == nullptr || output->bytes == 0) {
    return 7;
  }
  return 0;
}
