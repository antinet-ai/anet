#include "signal/lite/kernels/kernel_util.h"

#include <stddef.h>
#include <stdint.h>

#include "flatbuffers/flexbuffers.h"
#include "anet_runtime/c/c_api_opaque.h"
#include "anet_runtime/c/common.h"

namespace anet_runtime {
namespace anet_micro_runtime_signal {
namespace lite {

int GetFlatSize(const AnetRuntimeOpaqueTensor* tensor) {
  int flat_size = 1;
  int num_dims = AnetRuntimeOpaqueTensorNumDims(tensor);
  for (int i = 0; i < num_dims; ++i) {
    flat_size *= AnetRuntimeOpaqueTensorDim(tensor, i);
  }
  return flat_size;
}

flexbuffers::Map GetFlexbufferMap(const char* buffer, size_t length) {
  if (buffer == nullptr || length == 0) {
    return flexbuffers::Map::EmptyMap();
  }
  return flexbuffers::GetRoot(reinterpret_cast<const uint8_t*>(buffer), length)
      .AsMap();
}

AnetRuntimeOperator* MakeOperator(
    const char* custom_name,
    void* (*init)(void*, AnetRuntimeOpaqueContext*, const char*, size_t),
    void (*free_fn)(void*, AnetRuntimeOpaqueContext*, void*),
    AnetRuntimeStatus (*prepare)(void*, AnetRuntimeOpaqueContext*, AnetRuntimeOpaqueNode*),
    AnetRuntimeStatus (*invoke)(void*, AnetRuntimeOpaqueContext*, AnetRuntimeOpaqueNode*)) {
  AnetRuntimeOperator* op =
      AnetRuntimeOperatorCreate(kAnetRuntimeBuiltinCustom, custom_name, /*version=*/1,
                           /*user_data=*/nullptr);
  if (init != nullptr) {
    AnetRuntimeOperatorSetInitWithData(op, init);
  }
  if (free_fn != nullptr) {
    AnetRuntimeOperatorSetFreeWithData(op, free_fn);
  }
  AnetRuntimeOperatorSetPrepareWithData(op, prepare);
  AnetRuntimeOperatorSetInvokeWithData(op, invoke);
  return op;
}

::AnetRuntimeRegistration MakeRegistration(const char* custom_name,
                                      AnetRuntimeOperator* op) {
  ::AnetRuntimeRegistration reg{};
  reg.builtin_code = kAnetRuntimeBuiltinCustom;
  reg.custom_name = custom_name;
  reg.version = 1;
  reg.registration_external = op;
  return reg;
}

}  // namespace lite
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
