#ifndef ANET_RUNTIME_MICRO_BENCHMARKS_MICRO_BENCHMARK_H_
#define ANET_RUNTIME_MICRO_BENCHMARKS_MICRO_BENCHMARK_H_

#include <climits>

#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_op_resolver.h"
#include "anet_runtime/micro/micro_profiler_interface.h"
#include "anet_runtime/micro/micro_resource_variable.h"
#include "anet_runtime/micro/micro_time.h"
#include "anet_runtime/micro/recording_micro_interpreter.h"

namespace anet_runtime {
namespace micro {

template <typename inputT>
class MicroBenchmarkRunner {
 public:
  // The lifetimes of model, op_resolver, tensor_arena, profiler must exceed
  // that of the created MicroBenchmarkRunner object.
  MicroBenchmarkRunner(const uint8_t* model,
                       const anet_runtime::MicroOpResolver* op_resolver,
                       uint8_t* tensor_arena, int tensor_arena_size,
                       MicroProfilerInterface* profiler,
                       int num_resource_variables = 0)
      : allocator_(
            RecordingMicroAllocator::Create(tensor_arena, tensor_arena_size)),
        interpreter_(
            GetModel(model), *op_resolver, allocator_,
            MicroResourceVariables::Create(allocator_, num_resource_variables),
            profiler) {
    interpreter_.AllocateTensors();
  }

  void RunSingleIteration() {
    // Run the model on this input and make sure it succeeds.
    AnetRuntimeStatus invoke_status = interpreter_.Invoke();
    if (invoke_status == kAnetRuntimeError) {
      MicroPrintf("Invoke failed.");
    }
  }

  int NumInputs() { return interpreter_.inputs().size(); }

  void SetRandomInput(const int random_seed, int input_index = 0) {
    // The pseudo-random number generator is initialized to a constant seed
    std::srand(random_seed);
    AnetRuntimeTensor* input = interpreter_.input(input_index);

    // Pre-populate input tensor with random values.
    int input_length = input->bytes / sizeof(inputT);
    inputT* input_values = anet_runtime::micro::GetTensorData<inputT>(input);
    for (int i = 0; i < input_length; i++) {
      // Pre-populate input tensor with a random value based on a constant seed.
      input_values[i] = static_cast<inputT>(
          std::rand() % (std::numeric_limits<inputT>::max() -
                         std::numeric_limits<inputT>::min() + 1));
    }
  }

  void SetInput(const inputT* custom_input, int input_index = 0) {
    AnetRuntimeTensor* input = interpreter_.input(input_index);
    inputT* input_buffer = anet_runtime::micro::GetTensorData<inputT>(input);
    int input_length = input->bytes / sizeof(inputT);
    for (int i = 0; i < input_length; i++) {
      input_buffer[i] = custom_input[i];
    }
  }

  void PrintAllocations() const {
    interpreter_.GetMicroAllocator().PrintAllocations();
  }

 private:
  anet_runtime::RecordingMicroAllocator* allocator_;
  anet_runtime::RecordingMicroInterpreter interpreter_;
};

}  // namespace micro

using micro::MicroBenchmarkRunner;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_BENCHMARKS_MICRO_BENCHMARK_H_
