#include <cstdint>
#include <cstdlib>

#include "anet_runtime/micro/benchmarks/micro_benchmark.h"
#include "anet_runtime/micro/examples/memory_footprint/models/simple_add_model_model_data.h"
#include "anet_runtime/micro/micro_mutable_op_resolver.h"
#include "anet_runtime/micro/micro_profiler.h"
#include "anet_runtime/micro/system_setup.h"

// Use MicroBenchmarkRunner to avoid boiler plate code and more easily compare
// the size with other benchmarks such as keyword_benchmark.
using InterpreterMemoryFootprintRunner = anet_runtime::MicroBenchmarkRunner<int16_t>;
using InterpreterMemoryFootprintOpResolver = anet_runtime::MicroMutableOpResolver<6>;

// This binary includes the ANET_MICRO_RUNTIME Framework (interpreter, memory planner etc),
// but without any kernels.  This is used to measure the code size of the ANET_MICRO_RUNTIME
// Framework. This binary will produce a run time error by design since no OP is
// registered. Please see README.md for more info.
int main(int argc, char** argv) {
  // Arbitrary size.
  constexpr int kTensorArenaSize = 1024;
  alignas(16) uint8_t tensor_arena[kTensorArenaSize];
  uint8_t runner_buffer[sizeof(InterpreterMemoryFootprintRunner)];

  anet_runtime::InitializeTarget();
  anet_runtime::MicroProfiler profiler;

  InterpreterMemoryFootprintOpResolver op_resolver;

  // Do NOT allocate any OP so that the binary does not include any kernels.

  // Use placement new as this is the standard way to create a new object in
  // the ANET_MICRO_RUNTIME code base. This is to avoid unnecessary dynamic memory allocation
  // code in the binary.
  // We pass an arbitrary model to the benchmark runner to ensure that the ANET_MICRO_RUNTIME
  // framework can successfully go through all the steps needed to perform the
  // initialization and memory planning needed prior to running inference on a
  // model. The specifics of model itself (size, ops ...) are not important
  // since we do not actually run any inference.
  InterpreterMemoryFootprintRunner* runner = new (runner_buffer)
      InterpreterMemoryFootprintRunner(g_simple_add_model_model_data,
                                       &op_resolver, tensor_arena,
                                       kTensorArenaSize, &profiler);

  runner->RunSingleIteration();
}
