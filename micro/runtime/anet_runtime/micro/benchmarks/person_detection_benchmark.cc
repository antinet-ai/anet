#include "anet_runtime/micro/benchmarks/micro_benchmark.h"
#include "anet_runtime/micro/examples/person_detection/model_settings.h"
#include "anet_runtime/micro/examples/person_detection/testdata/no_person_image_data.h"
#include "anet_runtime/micro/examples/person_detection/testdata/person_image_data.h"
#include "anet_runtime/micro/kernels/conv.h"
#include "anet_runtime/micro/kernels/fully_connected.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_interpreter.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_mutable_op_resolver.h"
#include "anet_runtime/micro/micro_profiler.h"
#include "anet_runtime/micro/micro_utils.h"
#include "anet_runtime/micro/models/person_detect_model_data.h"
#include "anet_runtime/micro/system_setup.h"

/*
 * Person Detection benchmark.  Evaluates runtime performance of the visual
 * wakewords person detection model.  This is the same model found in
 * examples/person_detection.
 */

namespace anet_runtime {

#ifdef ETHOS_U
using PersonDetectionOpResolver = MicroMutableOpResolver<1>;
#else
using PersonDetectionOpResolver = MicroMutableOpResolver<6>;
#endif
using PersonDetectionBenchmarkRunner = MicroBenchmarkRunner<int8_t>;

// Create an area of memory to use for input, output, and intermediate arrays.
// Align arena to 16 bytes to avoid alignment warnings on certain platforms.
constexpr int kTensorArenaSize = 135 * 1024;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

uint8_t op_resolver_buffer[sizeof(PersonDetectionOpResolver)];
uint8_t benchmark_runner_buffer[sizeof(PersonDetectionBenchmarkRunner)];

// Initialize benchmark runner instance explicitly to avoid global init order
// issues on Sparkfun. Use new since static variables within a method
// are automatically surrounded by locking, which breaks bluepill.
PersonDetectionBenchmarkRunner* CreateBenchmarkRunner(MicroProfiler* profiler) {
  // We allocate PersonDetectionOpResolver from a global buffer
  // because the object's lifetime must exceed that of the
  // PersonDetectionBenchmarkRunner object.
  PersonDetectionOpResolver* op_resolver =
      new (op_resolver_buffer) PersonDetectionOpResolver();
#ifdef ETHOS_U
  op_resolver->AddEthosU();
#else
  op_resolver->AddFullyConnected(anet_runtime::Register_FULLY_CONNECTED_INT8());
  op_resolver->AddConv2D(anet_runtime::Register_CONV_2D_INT8REF());
  op_resolver->AddDepthwiseConv2D();
  op_resolver->AddSoftmax();
  op_resolver->AddAveragePool2D(anet_runtime::Register_AVERAGE_POOL_2D_INT8());
  op_resolver->AddReshape();
#endif
  return new (benchmark_runner_buffer)
      PersonDetectionBenchmarkRunner(g_person_detect_model_data, op_resolver,
                                     tensor_arena, kTensorArenaSize, profiler);
}

void PersonDetectionNIerations(const int8_t* input, int iterations,
                               const char* tag,
                               PersonDetectionBenchmarkRunner& benchmark_runner,
                               MicroProfiler& profiler) {
  benchmark_runner.SetInput(input);
  uint32_t ticks = 0;
  for (int i = 0; i < iterations; ++i) {
    profiler.ClearEvents();
    benchmark_runner.RunSingleIteration();
    ticks += profiler.GetTotalTicks();
  }
  MicroPrintf("%s took %u ticks (%u ms)", tag, ticks, TicksToMs(ticks));
}

}  // namespace anet_runtime

int main(int argc, char** argv) {
  anet_runtime::InitializeTarget();

  anet_runtime::MicroProfiler profiler;

  uint32_t event_handle = profiler.BeginEvent("InitializeBenchmarkRunner");
  anet_runtime::PersonDetectionBenchmarkRunner* benchmark_runner =
      anet_runtime::CreateBenchmarkRunner(&profiler);
  profiler.EndEvent(event_handle);
  profiler.Log();
  MicroPrintf("");  // null MicroPrintf serves as a newline.

  anet_runtime::PersonDetectionNIerations(
      reinterpret_cast<const int8_t*>(g_person_image_data), 1,
      "WithPersonDataIterations(1)", *benchmark_runner, profiler);
  profiler.Log();
  MicroPrintf("");  // null MicroPrintf serves as a newline.

  anet_runtime::PersonDetectionNIerations(
      reinterpret_cast<const int8_t*>(g_no_person_image_data), 1,
      "NoPersonDataIterations(1)", *benchmark_runner, profiler);
  profiler.Log();
  MicroPrintf("");  // null MicroPrintf serves as a newline.

  anet_runtime::PersonDetectionNIerations(
      reinterpret_cast<const int8_t*>(g_person_image_data), 10,
      "WithPersonDataIterations(10)", *benchmark_runner, profiler);
  MicroPrintf("");  // null MicroPrintf serves as a newline.

  anet_runtime::PersonDetectionNIerations(
      reinterpret_cast<const int8_t*>(g_no_person_image_data), 10,
      "NoPersonDataIterations(10)", *benchmark_runner, profiler);
  MicroPrintf("");  // null MicroPrintf serves as a newline.
}
