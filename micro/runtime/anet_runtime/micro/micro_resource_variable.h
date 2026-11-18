#ifndef ANET_RUNTIME_MICRO_MICRO_RESOURCE_VARIABLE_H_
#define ANET_RUNTIME_MICRO_MICRO_RESOURCE_VARIABLE_H_

#include <cstdint>

#include "anet_runtime/micro/micro_allocator.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {

class MicroResourceVariables {
 public:
  // Create
  static MicroResourceVariables* Create(MicroAllocator* allocator,
                                        int num_variables);

  // Creates a resource variable if none is available for the given container
  // and shared name pair. Returns the resource ID corresponding to the
  // container and shared name pair. If allocation fails, the returned resource
  // ID will be negative. The the container and shared_name must outlive this
  // class.
  int CreateIdIfNoneFound(const char* container, const char* shared_name);

  // Read the resource buffer associated with the given ID into the given
  // tensor.
  AnetRuntimeStatus Read(int id, const AnetRuntimeEvalTensor* tensor);

  // Allocates the resource buffer if none has been allocated, based on the
  // length of the input tensor. Copies input tensor contents to the resource
  // buffer.
  AnetRuntimeStatus Allocate(int id, AnetRuntimeContext* context,
                        const AnetRuntimeTensor* tensor);

  // Copies input_buffer contents to the resource buffer.
  // AllocateResourceVariable with a Antinet runtime tensor must have been called first
  // in order to allocate the resource buffer.
  AnetRuntimeStatus Assign(int id, size_t count_bytes, const void* input_buffer);

  // Zeros out all resource buffers.
  AnetRuntimeStatus ResetAll();

 private:
  int FindId(const char* container, const char* shared_name);

  // Micro resource contains the mapping between resource container/name strings
  // and resource IDs. Each resource ID corresponds to a resource buffer
  // pointer. The resource ID is created during the VAR_HANDLE operator
  // preparation stage. The resource buffer pointer is created during
  // ASSIGN_VARIABLE preparation stage based on the size of the AnetRuntimeTensor
  // being assigned.
  struct MicroResourceVariable {
    const char* container;
    const char* shared_name;
    void* resource_buffer;

    // This is only for verifying read size.
    size_t bytes;
    // Initialization default value
    int8_t default_value;
  };

  MicroResourceVariables(MicroResourceVariable* variables,
                         int max_variable_count)
      : resource_variables_(variables),
        max_variable_count_(max_variable_count),
        num_resource_variables_(0) {}

  MicroResourceVariable* resource_variables_;
  int max_variable_count_;
  int num_resource_variables_;
};

}  // namespace micro

using micro::MicroResourceVariables;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_MICRO_RESOURCE_VARIABLE_H_
