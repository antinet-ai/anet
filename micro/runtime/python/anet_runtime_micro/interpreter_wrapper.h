#ifndef ANET_RUNTIME_MICRO_TOOLS_PYTHON_INTERPRETER_WRAPPER_H_
#define ANET_RUNTIME_MICRO_TOOLS_PYTHON_INTERPRETER_WRAPPER_H_

#include <Python.h>

#include "python/anet_runtime_micro/python_ops_resolver.h"
#include "anet_runtime/micro/micro_allocator.h"
#include "anet_runtime/micro/micro_context.h"
#include "anet_runtime/micro/micro_interpreter.h"
#include "anet_runtime/micro/recording_micro_allocator.h"

namespace anet_runtime {

// Allocation Recording is mutually exclusive from the PreserveAllTensors
// debugging feature because PreserveAllTensors uses the LinearMemoryPlanner.
// This means that the Allocations recorded by the RecordingMicroAllocator
// wouldn't be accurate because the GreedyMemoryPlanner would have to be used.
// So this Enum was made to represent the two possible modes/configs you can use
// the python interpreter for.
enum InterpreterConfig {
  kAllocationRecording = 0,
  kPreserveAllTensors = 1,
};

class InterpreterWrapper {
 public:
  InterpreterWrapper(
      PyObject* model_data, const std::vector<std::string>& registerers_by_name,
      size_t arena_size, int num_resource_variables,
      InterpreterConfig config = InterpreterConfig::kAllocationRecording,
      size_t alt_decompression_memory_size = 0);
  ~InterpreterWrapper();

  void PrintAllocations();
  int Invoke();
  int Reset();
  void SetInputTensor(PyObject* data, size_t index);
  PyObject* GetOutputTensor(size_t index) const;
  PyObject* GetInputTensorDetails(size_t index) const;
  PyObject* GetOutputTensorDetails(size_t index) const;
  PyObject* GetTensor(size_t tensor_index, size_t subgraph_index = 0);

 private:
  anet_runtime::MicroAllocator* allocator_ = nullptr;
  anet_runtime::RecordingMicroAllocator* recording_allocator_ = nullptr;
  const PyObject* model_;
  std::unique_ptr<uint8_t[]> memory_arena_;
  std::unique_ptr<uint8_t[]> alt_decompression_memory_;
  anet_runtime::MicroContext::AlternateMemoryRegion alt_decompression_region_;
  anet_runtime::PythonOpsResolver python_ops_resolver_;
  anet_runtime::MicroInterpreter* interpreter_;
};

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_TOOLS_PYTHON_INTERPRETER_WRAPPER_H_
