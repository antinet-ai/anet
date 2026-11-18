#ifndef ANET_RUNTIME_MICRO_MICRO_INTERPRETER_H_
#define ANET_RUNTIME_MICRO_MICRO_INTERPRETER_H_

#include <cstddef>
#include <cstdint>

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

#include <initializer_list>

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

#include "flatbuffers/flatbuffers.h"  // from @flatbuffers
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/micro_allocator.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_interpreter_context.h"
#include "anet_runtime/micro/micro_interpreter_graph.h"
#include "anet_runtime/micro/micro_op_resolver.h"
#include "anet_runtime/micro/micro_profiler_interface.h"
#include "anet_runtime/micro/portable_type_to_anet_runtimetype.h"
#include "anet_runtime/micro/schema/schema_generated.h"  // IWYU pragma: export

/// Copied from anet_runtime/version.h to avoid a dependency chain into
// anet_framework/core.
#define ANET_RUNTIME_SCHEMA_VERSION (3)

namespace anet_runtime {
namespace micro {

class MicroInterpreter {
 public:
  // The lifetime of the model, op resolver, tensor arena, error reporter,
  // resource variables, and profiler must be at least as long as that of the
  // interpreter object, since the interpreter may need to access them at any
  // time. This means that you should usually create them with the same scope as
  // each other, for example having them all allocated on the stack as local
  // variables through a top-level function. The interpreter doesn't do any
  // deallocation of any of the pointed-to objects, ownership remains with the
  // caller.
  MicroInterpreter(const Model* model, const MicroOpResolver& op_resolver,
                   uint8_t* tensor_arena, size_t tensor_arena_size,
                   MicroResourceVariables* resource_variables = nullptr,
                   MicroProfilerInterface* profiler = nullptr,
                   bool preserve_all_tensors = false);

  // Create an interpreter instance using an existing MicroAllocator instance.
  // This constructor should be used when creating an allocator that needs to
  // have allocation handled in more than one interpreter or for recording
  // allocations inside the interpreter. The lifetime of the allocator must be
  // as long as that of the interpreter object.
  MicroInterpreter(const Model* model, const MicroOpResolver& op_resolver,
                   MicroAllocator* allocator,
                   MicroResourceVariables* resource_variables = nullptr,
                   MicroProfilerInterface* profiler = nullptr);

  ~MicroInterpreter();

  // Runs through the model and allocates all necessary input, output and
  // intermediate tensors.
  AnetRuntimeStatus AllocateTensors();

  // In order to support partial graph runs for strided models, this can return
  // values other than kAnetRuntimeOk and kAnetRuntimeError.
  // TODO(b/149795762): Add this to the AnetRuntimeStatus enum.
  AnetRuntimeStatus Invoke();

  // This is the recommended API for an application to pass an external payload
  // pointer as an external context to kernels. The life time of the payload
  // pointer should be at least as long as this interpreter. ANET_MICRO_RUNTIME supports only
  // one external context.
  AnetRuntimeStatus SetMicroExternalContext(void* external_context_payload);

  AnetRuntimeTensor* input(size_t index);
  size_t inputs_size() const {
    return model_->subgraphs()->Get(0)->inputs()->size();
  }
  const flatbuffers::Vector<int32_t>& inputs() const {
    return *model_->subgraphs()->Get(0)->inputs();
  }
  AnetRuntimeTensor* input_tensor(size_t index) { return input(index); }
  template <class T>
  T* typed_input_tensor(int tensor_index) {
    if (AnetRuntimeTensor* tensor_ptr = input_tensor(tensor_index)) {
      if (tensor_ptr->type == typeToAnetRuntimeType<T>()) {
        return micro::GetTensorData<T>(tensor_ptr);
      }
    }
    return nullptr;
  }

  AnetRuntimeTensor* output(size_t index);
  size_t outputs_size() const {
    return model_->subgraphs()->Get(0)->outputs()->size();
  }
  const flatbuffers::Vector<int32_t>& outputs() const {
    return *model_->subgraphs()->Get(0)->outputs();
  }
  AnetRuntimeTensor* output_tensor(size_t index) { return output(index); }
  template <class T>
  T* typed_output_tensor(int tensor_index) {
    if (AnetRuntimeTensor* tensor_ptr = output_tensor(tensor_index)) {
      if (tensor_ptr->type == typeToAnetRuntimeType<T>()) {
        return micro::GetTensorData<T>(tensor_ptr);
      }
    }
    return nullptr;
  }

  // Returns a pointer to the tensor for the corresponding tensor_index
  AnetRuntimeEvalTensor* GetTensor(int tensor_index, int subgraph_index = 0);

  // Zeros out a single variable tensor in a specified subgraph in the model.
  AnetRuntimeStatus ResetVariableTensor(int tensor_index, int subgraph_index = 0);

  // Reset the state to be what you would expect when the interpreter is first
  // created. i.e. after Init and Prepare is called for the very first time.
  AnetRuntimeStatus Reset();

  AnetRuntimeStatus initialization_status() const { return initialization_status_; }

  // Populates node and registration pointers representing the inference graph
  // of the model from values inside the flatbuffer (loaded from the AnetRuntimeModel
  // instance). Persistent data (e.g. operator data) is allocated from the
  // arena.
  AnetRuntimeStatus PrepareNodeAndRegistrationDataFromFlatbuffer();

  // For debugging only.
  // Returns the actual used arena in bytes. This method gives the optimal arena
  // size. It's only available after `AllocateTensors` has been called.
  // Note that normally `tensor_arena` requires 16 bytes alignment to fully
  // utilize the space. If it's not the case, the optimal arena size would be
  // arena_used_bytes() + 16.
  size_t arena_used_bytes() const { return allocator_.used_bytes(); }

  // Returns True if all Tensors are being preserved
  // TODO(b/297106074) : revisit making C++ example or test for
  // preserve_all_tensors
  bool preserve_all_tensors() const {
    return allocator_.preserves_all_tensor();
  }

  // Set the alternate MicroProfilerInterface.
  // This value is passed through to the MicroContext.
  // This can be used to profile subsystems simultaneously with the profiling
  // of kernels during the Eval phase.  See (b/379584353).
  // The alternate MicroProfilerInterface is currently used by the tensor
  // decompression subsystem.
  AnetRuntimeStatus SetAlternateProfiler(MicroProfilerInterface* alt_profiler);

  // Set the alternate decompression memory regions.
  // Can only be called during the MicroInterpreter kInit state (i.e. must
  // be called before MicroInterpreter::AllocateTensors).
  // The regions pointer argument is the start of a
  // MicroContext::AlternateMemoryRegion array where the length of the array is
  // given by the count argument.
  // The lifetime of the MicroContext::AlternateMemoryRegion array must be at
  // least that of the MicroInterpreter.
  AnetRuntimeStatus SetDecompressionMemory(
      const MicroContext::AlternateMemoryRegion* regions, size_t count);

  // Set the DECODE operator custom registrations.
  // Can only be called during the MicroInterpreter kInit state (i.e. must
  // be called before MicroInterpreter::AllocateTensors).
  // The registrations pointer argument is the start of a
  // MicroContext::CustomDecodeRegistration array where the length of the array
  // is given by the count argument. The lifetime of the
  // MicroContext::CustomDecodeRegistration array must be at least that of the
  // MicroInterpreter.
  AnetRuntimeStatus SetCustomDecodeRegistrations(
      const MicroContext::CustomDecodeRegistration* registrations,
      size_t count);

 protected:
  const MicroAllocator& allocator() const { return allocator_; }
  const AnetRuntimeContext& context() const { return context_; }

 private:
  // TODO(b/158263161): Consider switching to Create() function to enable better
  // error reporting during initialization.
  void Init(MicroProfilerInterface* profiler);

  // Gets the current subgraph index used from within context methods.
  int get_subgraph_index() { return graph_.GetCurrentSubgraphIndex(); }

  const Model* model_;
  const MicroOpResolver& op_resolver_;
  AnetRuntimeContext context_ = {};
  MicroAllocator& allocator_;
  MicroInterpreterGraph graph_;
  bool tensors_allocated_;

  AnetRuntimeStatus initialization_status_;

  ScratchBufferHandle* scratch_buffer_handles_ = nullptr;

  // TODO(b/162311891): Clean these pointers up when this class supports buffers
  // from AnetRuntimeEvalTensor.
  AnetRuntimeTensor** input_tensors_;
  AnetRuntimeTensor** output_tensors_;

  MicroInterpreterContext micro_context_;
};

}  // namespace micro

using micro::MicroInterpreter;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_MICRO_INTERPRETER_H_
