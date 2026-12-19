#ifndef ANET_RUNTIME_MICRO_RECORDING_MICRO_INTERPRETER_H_
#define ANET_RUNTIME_MICRO_RECORDING_MICRO_INTERPRETER_H_

#include "anet_runtime/micro/micro_interpreter.h"
#include "anet_runtime/micro/micro_profiler_interface.h"
#include "anet_runtime/micro/recording_micro_allocator.h"

namespace anet_runtime {
namespace micro {

// Utility subclass that enables internal recordings of the MicroInterpreter.
// This class should be used to audit and analyze memory arena usage for a given
// model and interpreter.
//
// After construction and the first Invoke() or AllocateTensors() call - the
// memory usage is recorded and available through the GetMicroAllocator()
// function. See RecordingMicroAlloctor for more details on what is currently
// recorded from arena allocations.
//
// It is recommended for users to increase the tensor arena size by at least 1kb
// to ensure enough additional memory is available for internal recordings.
class RecordingMicroInterpreter : public MicroInterpreter {
 public:
  RecordingMicroInterpreter(const Model* model,
                            const MicroOpResolver& op_resolver,
                            uint8_t* tensor_arena, size_t tensor_arena_size,
                            MicroResourceVariables* resource_variable = nullptr,
                            MicroProfilerInterface* profiler = nullptr)
      : MicroInterpreter(
            model, op_resolver,
            RecordingMicroAllocator::Create(tensor_arena, tensor_arena_size),
            resource_variable, profiler),
        recording_micro_allocator_(
            static_cast<const RecordingMicroAllocator&>(allocator())) {}

  RecordingMicroInterpreter(const Model* model,
                            const MicroOpResolver& op_resolver,
                            RecordingMicroAllocator* allocator,
                            MicroResourceVariables* resource_variable = nullptr,
                            MicroProfilerInterface* profiler = nullptr)
      : MicroInterpreter(model, op_resolver, allocator, resource_variable,
                         profiler),
        recording_micro_allocator_(*allocator) {}

  const RecordingMicroAllocator& GetMicroAllocator() const {
    return recording_micro_allocator_;
  }

 private:
  const RecordingMicroAllocator& recording_micro_allocator_;
};

}  // namespace micro

using micro::RecordingMicroInterpreter;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_RECORDING_MICRO_INTERPRETER_H_
